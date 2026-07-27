"""Admission control.

`LLM.parallelism()` in the original interface returns a constant, and for a
vendor with a fixed published rate limit that is the right shape: you look the
number up, you divide by your replica count, you hard-code it.

Vertex is not that vendor. Gemini on pay-as-you-go is served from *dynamic
shared quota*: a global pool with no per-project QPM, allocated against
real-time demand from every other tenant. There is no number to look up, and
the correct concurrency at 09:00 is not the correct concurrency at 09:05. A
constant is either too low (leaving throughput unused most of the time) or too
high (generating 429s, retries, and latency that is pure waste).

So this module offers two limiters behind one interface:

  * `StaticLimiter` — the existing behaviour, kept so it can be the control
    arm in a benchmark rather than a strawman.
  * `AdaptiveLimiter` — AIMD, the same control law TCP uses for exactly this
    problem: probe upward gently while things are fine, back off sharply the
    moment the far end signals congestion.

`parallelism()` still returns an int, so nothing that called it breaks; it now
returns the *current* limit rather than a hard-coded one.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


@dataclass
class LimiterStats:
    increases: int = 0
    decreases: int = 0
    max_limit: int = 0
    min_limit: int = 0
    history: list[tuple[float, int]] = field(default_factory=list)
    """(monotonic_timestamp, limit) samples, appended on every change. Feeds the
    limit-over-time chart in the write-up."""


class Limiter(ABC):
    """Admission control for in-flight requests.

    Deliberately does *not* infer congestion from exceptions passing through
    `slot()`. Retries are handled inside the slot, so by the time an exception
    escapes, the interesting signal — the individual 429s — has already been
    swallowed. Providers report those explicitly via `on_throttle()`, wired to
    `with_retries(on_retryable=...)`.
    """

    def __init__(self, limit: int) -> None:
        self._limit = max(1, limit)
        self._in_flight = 0
        self._cond = asyncio.Condition()
        self.stats = LimiterStats(max_limit=self._limit, min_limit=self._limit)

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def in_flight(self) -> int:
        return self._in_flight

    async def acquire(self) -> None:
        async with self._cond:
            while self._in_flight >= self._limit:
                await self._cond.wait()
            self._in_flight += 1

    async def release(self) -> None:
        async with self._cond:
            self._in_flight -= 1
            self._cond.notify(1)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            await self.release()

    # B027: deliberately concrete no-ops rather than abstract methods. A limiter
    # that ignores congestion signals is a valid limiter — that is exactly what
    # StaticLimiter is — so forcing every subclass to implement these would add
    # empty overrides for no benefit.
    def on_success(self) -> None:  # noqa: B027 # pragma: no cover
        pass

    def on_throttle(self) -> None:  # noqa: B027 # pragma: no cover
        pass

    @abstractmethod
    def describe(self) -> str: ...


class StaticLimiter(Limiter):
    """Fixed concurrency cap — the control arm."""

    def describe(self) -> str:
        return f"static(limit={self._limit})"


class AdaptiveLimiter(Limiter):
    """AIMD concurrency control.

    Additive increase: one extra slot per *window* of successes, not per
    success. Growing by one per success is multiplicative in disguise and
    overshoots hard.

    Multiplicative decrease: cut by `beta` on congestion, then ignore further
    congestion signals for `cooldown_s`. Without that cooldown a single overload
    event — which arrives as N simultaneous 429s, one per in-flight request —
    would apply N consecutive cuts and collapse the limit to the floor for one
    transient blip.
    """

    def __init__(
        self,
        limit: int = 8,
        *,
        min_limit: int = 1,
        max_limit: int = 512,
        beta: float = 0.7,
        cooldown_s: float = 2.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(limit)
        self._min_limit = max(1, min_limit)
        self._max_limit = max(self._min_limit, max_limit)
        self._beta = beta
        self._cooldown_s = cooldown_s
        self._monotonic = monotonic
        self._success_credits = 0
        self._last_decrease_at = float("-inf")
        self._wakeups: set[asyncio.Task[None]] = set()
        self.stats.history.append((self._monotonic(), self._limit))

    def describe(self) -> str:
        return (
            f"aimd(limit={self._limit}, range=[{self._min_limit},{self._max_limit}], "
            f"beta={self._beta}, cooldown={self._cooldown_s}s)"
        )

    def on_success(self) -> None:
        if self._limit >= self._max_limit:
            return
        self._success_credits += 1
        if self._success_credits >= self._limit:
            self._success_credits = 0
            self._set_limit(self._limit + 1, increase=True)

    def on_throttle(self) -> None:
        now = self._monotonic()
        if now - self._last_decrease_at < self._cooldown_s:
            # Same congestion event as the cut we already made.
            return
        self._last_decrease_at = now
        self._success_credits = 0
        new_limit = max(self._min_limit, int(self._limit * self._beta))
        if new_limit < self._limit:
            self._set_limit(new_limit, increase=False)

    def _set_limit(self, new_limit: int, *, increase: bool) -> None:
        self._limit = new_limit
        if increase:
            self.stats.increases += 1
            # Raising the ceiling can admit more than one waiter, so wake all of
            # them; notify(1) would leave newly-available slots idle.
            self._wake_all()
        else:
            self.stats.decreases += 1
        self.stats.max_limit = max(self.stats.max_limit, new_limit)
        self.stats.min_limit = min(self.stats.min_limit, new_limit)
        self.stats.history.append((self._monotonic(), new_limit))

    def _wake_all(self) -> None:
        """Wake waiters after a limit increase, from a synchronous caller.

        `on_success()` is called from the retry path, which does not hold the
        condition's lock, and taking it here would mean making the hook async
        and threading `await` through every call site. Scheduling the wake-up
        instead keeps the hook cheap and synchronous.

        The task reference is held deliberately. ``asyncio`` keeps only a weak
        reference to a running task, so a fire-and-forget ``create_task`` can be
        garbage collected before it ever runs — and if this particular task is
        collected, the waiters it was going to wake stay blocked against a limit
        that has already been raised. Holding it until completion is the
        documented fix, not a style preference.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no loop (unit tests calling the hook directly)
            return
        task = loop.create_task(self._notify_all())
        self._wakeups.add(task)
        task.add_done_callback(self._wakeups.discard)

    async def _notify_all(self) -> None:
        async with self._cond:
            self._cond.notify_all()
