"""Retry policy.

Three properties matter here, in descending order of how expensive they are to
get wrong:

**Attempt state lives in a local variable.** Not ``threading.local``, which
does not isolate concurrent asyncio tasks sharing a thread -- every task on
that thread would see one shared counter. Not a ``ContextVar`` either, though
the reason is the mirror image and worth stating because the folklore usually
has it backwards: each ``asyncio.Task`` copies the context at creation, so
values set inside a task *are* correctly isolated from siblings, including
under ``gather``; what they do not do is propagate back out, so a caller
reading the variable afterwards sees its own untouched value rather than any
request's. A local in the coroutine frame has neither problem.

**Only retryable faults are retried.** Repeating a 400 produces the identical
400, and repeating an unrecognised failure is how a client turns a vendor blip
into a self-inflicted outage. Retryability is a property of the fault class
(see :mod:`llm.faults`) so the policy cannot disagree with classification.

**Both a bounded attempt count and a wall-clock deadline apply**, whichever
trips first. Attempts alone lets a slow-failing request consume unbounded time;
a deadline alone lets a fast-failing one burn the whole budget on retries.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Generic, TypeVar

from .faults import DeadlineExceededFault, ProviderFault, classify_exception

T = TypeVar("T")


@dataclass(slots=True)
class RetryOutcome(Generic[T]):
    """What the operation returned, and what it cost to get there."""

    value: T
    attempts: int
    faults: list[ProviderFault] = field(default_factory=list)
    total_delay_s: float = 0.0

    @property
    def retried(self) -> bool:
        return self.attempts > 1


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded-attempt, deadline-capped retry with full-jitter backoff."""

    max_attempts: int = 4
    deadline_s: float | None = 120.0
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError("delays must be non-negative")

    def backoff_for(
        self,
        attempt: int,
        fault: ProviderFault | None = None,
        rng: random.Random | None = None,
    ) -> float:
        """Delay before the attempt following ``attempt`` (1-based).

        Server guidance wins when present: a ``Retry-After`` is used verbatim
        rather than jittered, because the point of the header is that the
        server knows something we do not. Its absence is the expected case --
        whether this vendor sends it on throttle responses is unverified -- so
        the fallback is plain full jitter, which decorrelates a fleet of
        clients that all failed at the same instant. Equal-jitter and
        exponential-without-jitter both leave that thundering herd intact.
        """
        if fault is not None and fault.retry_after_s is not None:
            return max(0.0, fault.retry_after_s)
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        source = rng if rng is not None else random
        return source.uniform(0.0, max(0.0, ceiling))

    async def run(
        self,
        operation: Callable[[], Awaitable[T]],
        *,
        classify: Callable[[BaseException], ProviderFault] = classify_exception,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> RetryOutcome[T]:
        """Invoke ``operation`` until it succeeds or the budget runs out.

        ``classify`` is injected so this module stays vendor-neutral: the
        default understands transport failures and timeouts, and each adapter
        passes one that understands its own SDK's errors first.

        ``sleep``, ``clock`` and ``rng`` are injectable so tests can exercise
        backoff and deadline behaviour without real time passing -- a retry
        suite that actually sleeps is one nobody runs.

        Raises the final :class:`ProviderFault` on give-up, or
        :class:`DeadlineExceededFault` when the wall clock is what stopped us,
        with the underlying fault attached as ``__cause__``.
        """
        started = clock()
        # Deliberately a plain local: see module docstring.
        attempt = 0
        faults: list[ProviderFault] = []
        total_delay = 0.0

        while True:
            attempt += 1
            try:
                value = await operation()
            except Exception as exc:  # CancelledError is BaseException; let it fly
                fault = classify(exc)
                faults.append(fault)

                if not fault.retryable or attempt >= self.max_attempts:
                    raise fault from exc

                delay = self.backoff_for(attempt, fault, rng)

                if self.deadline_s is not None:
                    elapsed = clock() - started
                    if elapsed + delay >= self.deadline_s:
                        raise DeadlineExceededFault(
                            f"retry deadline of {self.deadline_s}s exhausted "
                            f"after {attempt} attempt(s); last fault "
                            f"{fault.fault_type}: {fault.message}",
                            http_status=fault.http_status,
                            detail=fault.detail,
                        ) from fault

                total_delay += delay
                await sleep(delay)
                continue

            return RetryOutcome(
                value=value,
                attempts=attempt,
                faults=faults,
                total_delay_s=total_delay,
            )


__all__ = ["RetryOutcome", "RetryPolicy"]
