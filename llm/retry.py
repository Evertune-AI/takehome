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
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TypeVar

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


@dataclass(frozen=True)
class RetryOutcome:
    """What it took to get the result: how many tries, and why each failed.

    Returned rather than collected through ambient state. An earlier version of
    this module used a ``ContextVar`` and a ``capture_retries()`` context
    manager, on the reasoning that asyncio gives each task its own copy of the
    context. That reasoning was wrong: a task's context copies the *binding*,
    not the mutable list it points at, so a single ``capture_retries()`` around
    an ``asyncio.gather`` of N requests silently merged all their events into
    one unattributable list. Returning the events makes per-request attribution
    structural instead of accidental.
    """

    attempts: int = 1
    events: tuple[RetryEvent, ...] = field(default_factory=tuple)

    @property
    def retry_count(self) -> int:
        """Number of attempts that failed."""
        return len(self.events)

    @property
    def backoff_s(self) -> float:
        """Time spent asleep between attempts — the caller's own waiting."""
        return sum(e.delay_s for e in self.events)

    @property
    def status_codes(self) -> list[int | None]:
        """HTTP status of each failed attempt, for separating 429s from 5xx."""
        return [e.status_code for e in self.events]


def outcome_of(exc: BaseException) -> RetryOutcome:
    """Recover the retry history from an exception that exhausted its budget.

    Failed requests need attempt accounting just as much as successful ones —
    arguably more — so the outcome is attached to the exception before it is
    re-raised rather than lost.
    """
    return getattr(exc, "retry_outcome", None) or RetryOutcome()


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff limits: how many tries, how long to wait, and how long in total."""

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
            capped = min(max(0.0, retry_after), self.max_retry_after_s)
            # Jitter the server hint too. A `Retry-After` is the *most*
            # correlated signal there is — every throttled client receives the
            # same value and would otherwise retry in the same instant, which is
            # exactly the synchronized pulse the full-jitter comment below
            # exists to prevent. Never retry earlier than the server asked, so
            # jitter upward.
            return (rng or random).uniform(capped, capped * 1.25)

        ceiling = min(self.max_delay_s, self.base_delay_s * self.multiplier ** (attempt - 1))
        # Full jitter: uniform over [0, ceiling] rather than ceiling +/- noise.
        # Under a correlated 429 storm every client computes the same ceiling,
        # so partial jitter still leaves them retrying in a synchronized pulse.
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
) -> tuple[T, RetryOutcome]:
    """Run `fn`, retrying only `RetryableError`. Returns `(result, outcome)`.

    `on_retryable` fires once per failed attempt, which is how the adaptive
    limiter learns about pressure it would otherwise never see: by the time an
    exception escapes this function, the retries have already succeeded or been
    exhausted.

    On exhaustion the `RetryOutcome` is attached to the raised exception as
    `retry_outcome` (read it with `outcome_of`), so a failed request's attempt
    history is not lost.

    `sleep`, `rng`, and `monotonic` are injectable so the policy can be tested
    without real time passing.
    """
    started = monotonic()
    attempt = 0
    events: list[RetryEvent] = []

    def attach(exc: BaseException) -> None:
        """Record the attempt history on an error leaving this function.

        Three P1 bugs in review were the same shape: an exit path that dropped
        this, so a failed request reported "one attempt, no failures" and its
        429s vanished from the offered-attempt error rate.

        The third slipped through an earlier version of this helper, because it
        was only wired into the `LLMError` handlers — an unclassified SDK or
        parsing exception on the final attempt bypassed every one of them and
        escaped bare. It is therefore applied in a blanket handler around the
        whole loop rather than at each raise, so the guarantee does not depend
        on anyone remembering. Assignment is best-effort: a handful of exception
        types define `__slots__`.
        """
        if getattr(exc, "retry_outcome", None) is None:
            with suppress(AttributeError):
                exc.retry_outcome = RetryOutcome(attempts=attempt, events=tuple(events))

    try:
        while True:
            attempt += 1
            remaining = policy.max_elapsed_s - (monotonic() - started)
            if remaining <= 0:
                attempt -= 1  # this attempt was never issued
                raise RetryableError(f"retry budget of {policy.max_elapsed_s}s exhausted")
            try:
                # Only arm a real timeout when running on the real clock. Tests
                # inject a fake `monotonic`, and `asyncio.timeout` always uses
                # the loop's real clock — so a fake clock near its budget would
                # arm a real deadline against a slow-but-valid call and kill it.
                if monotonic is not time.monotonic:
                    result = await fn()
                    if on_success is not None:
                        on_success()
                    return result, RetryOutcome(attempts=attempt, events=tuple(events))
                # Bound the call itself, not just the sleeps between calls.
                # Checking only before a backoff meant a single hung attempt
                # could run to the transport timeout (120s for Gemini) despite a
                # 60s retry budget, so the advertised deadline was not one.
                async with asyncio.timeout(remaining):
                    result = await fn()
            except TimeoutError as exc:
                # A hung attempt is a failed attempt. The docstring promises
                # `on_retryable` fires once per failure, and a limiter that
                # reacts to timeouts would otherwise never hear about them.
                if on_retryable is not None:
                    on_retryable(RetryableError("attempt timed out"))
                events.append(
                    RetryEvent(
                        attempt=attempt,
                        status_code=None,
                        error_class="TimeoutError",
                        delay_s=0.0,
                    )
                )
                raise RetryableError(
                    f"attempt exceeded remaining budget of {remaining:.1f}s"
                ) from exc
            except RetryableError as exc:
                if on_retryable is not None:
                    on_retryable(exc)

                giving_up = attempt >= policy.max_attempts
                delay = 0.0 if giving_up else policy.delay_for(attempt, exc.retry_after, rng)
                # Sleeping past the budget would fail anyway, so fail now.
                out_of_time = (monotonic() - started) + delay >= policy.max_elapsed_s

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
            return result, RetryOutcome(attempts=attempt, events=tuple(events))
    except BaseException as exc:
        attach(exc)
        raise
