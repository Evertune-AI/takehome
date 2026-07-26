"""Retry policy shared by every provider.

Two things here are load-testing concerns as much as correctness concerns:

  * **Attempts are counted and returned.** If a request succeeds on its third
    try, its end-to-end latency includes two backoff sleeps. A harness that
    reports only "success" and total latency, without attempt counts, cannot
    tell a healthy backend from a heavily-throttled one that retries hid. That
    ambiguity is exactly why two careful people can measure the same endpoint
    and report "0% errors" and "6% errors" respectively.

  * **Retries are bounded by wall-clock as well as attempt count.** Under
    dynamic shared quota a 429 storm can last longer than an exponential
    backoff ladder is willing to wait, and an unbounded ladder converts vendor
    throttling into caller-side queue growth.
"""

from __future__ import annotations

import asyncio
import random
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterator, TypeVar

from llm.errors import RetryableError

T = TypeVar("T")


@dataclass(frozen=True)
class RetryEvent:
    """One failed attempt that was retried (or would have been)."""

    attempt: int
    status_code: int | None
    error_class: str
    delay_s: float
    retry_after: float | None = None


_retry_events: ContextVar[list[RetryEvent] | None] = ContextVar(
    "llm_retry_events", default=None
)


@contextmanager
def capture_retries() -> Iterator[list[RetryEvent]]:
    """Collect the retry events of calls made inside this block.

    A ``ContextVar`` rather than a callback parameter because retries happen
    several frames below the caller, and asyncio gives each task its own copy of
    the context — so concurrent requests capture their own events without any
    correlation id being threaded through.

    This is what makes it possible to report *why* a request was slow: three
    429s and two backoffs, or one clean but genuinely slow call.
    """
    events: list[RetryEvent] = []
    token = _retry_events.set(events)
    try:
        yield events
    finally:
        _retry_events.reset(token)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    max_elapsed_s: float = 60.0
    base_delay_s: float = 0.5
    max_delay_s: float = 20.0
    multiplier: float = 2.0
    respect_retry_after: bool = True
    max_retry_after_s: float = 30.0
    """Cap on server-supplied `Retry-After`. A backend under real distress can
    ask for a delay longer than the caller's own deadline; honoring that
    blindly turns a retry into a hang."""

    def delay_for(
        self,
        attempt: int,
        retry_after: float | None = None,
        rng: random.Random | None = None,
    ) -> float:
        """Backoff before the next attempt. `attempt` is 1-based."""
        if self.respect_retry_after and retry_after is not None:
            return min(max(0.0, retry_after), self.max_retry_after_s)

        ceiling = min(self.max_delay_s, self.base_delay_s * self.multiplier ** (attempt - 1))
        # Full jitter: uniform over [0, ceiling] rather than ceiling +/- noise.
        # Under a correlated 429 storm every client computes the same ceiling,
        # so partial jitter still leaves them retrying in a synchronised pulse.
        # Full jitter spreads them across the whole window.
        return (rng or random).uniform(0.0, ceiling)


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    on_retryable: Callable[[RetryableError], None] | None = None,
    on_success: Callable[[], None] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> tuple[T, int]:
    """Run `fn`, retrying only `RetryableError`. Returns `(result, attempts)`.

    `on_retryable` fires once per throttled or failed attempt, which is how the
    adaptive limiter learns about pressure it would otherwise never see: by the
    time an exception escapes this function, the retries have already succeeded
    or been exhausted.

    `sleep`, `rng`, and `monotonic` are injectable so the policy can be tested
    without real time passing.
    """
    started = monotonic()
    attempt = 0

    while True:
        attempt += 1
        try:
            result = await fn()
        except RetryableError as exc:
            if on_retryable is not None:
                on_retryable(exc)

            giving_up = attempt >= policy.max_attempts
            delay = 0.0 if giving_up else policy.delay_for(attempt, exc.retry_after, rng)
            # Sleeping past the budget would fail anyway, so fail now.
            out_of_time = (monotonic() - started) + delay >= policy.max_elapsed_s

            events = _retry_events.get()
            if events is not None:
                events.append(
                    RetryEvent(
                        attempt=attempt,
                        status_code=exc.status_code,
                        error_class=type(exc).__name__,
                        delay_s=0.0 if (giving_up or out_of_time) else delay,
                        retry_after=exc.retry_after,
                    )
                )

            if giving_up or out_of_time:
                raise

            await sleep(delay)
            continue

        if on_success is not None:
            on_success()
        return result, attempt
