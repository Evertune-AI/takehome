"""AIMD admission control."""

from __future__ import annotations

import asyncio

from llm.concurrency import AdaptiveLimiter, StaticLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_additive_increase_takes_a_full_window_per_slot():
    """+1 per *window* of successes, not per success.

    Increasing on every success is multiplicative growth wearing an additive
    name, and it overshoots the service's capacity on the way up.
    """
    limiter = AdaptiveLimiter(limit=4, min_limit=1, max_limit=64, monotonic=FakeClock())

    for _ in range(3):
        limiter.on_success()
    assert limiter.limit == 4, "should not move before the window completes"

    limiter.on_success()
    assert limiter.limit == 5

    for _ in range(4):
        limiter.on_success()
    assert limiter.limit == 5, "the next window is wider"
    limiter.on_success()
    assert limiter.limit == 6


def test_multiplicative_decrease_on_throttle():
    clock = FakeClock()
    limiter = AdaptiveLimiter(limit=20, min_limit=1, beta=0.5, monotonic=clock)
    limiter.on_throttle()
    assert limiter.limit == 10


def test_cooldown_collapses_a_burst_into_one_cut():
    """A single overload arrives as N simultaneous 429s — one per in-flight
    request. Without a cooldown that is N consecutive cuts, and the limit hits
    the floor on one transient blip."""
    clock = FakeClock()
    limiter = AdaptiveLimiter(limit=32, min_limit=1, beta=0.5, cooldown_s=2.0, monotonic=clock)

    for _ in range(10):
        limiter.on_throttle()
    assert limiter.limit == 16, "one cut, not ten"

    clock.now += 2.5
    limiter.on_throttle()
    assert limiter.limit == 8, "a genuinely new event does cut again"


def test_limit_respects_floor_and_ceiling():
    clock = FakeClock()
    limiter = AdaptiveLimiter(limit=4, min_limit=2, max_limit=6, beta=0.1, monotonic=clock)

    for _ in range(20):
        clock.now += 10
        limiter.on_throttle()
    assert limiter.limit == 2

    for _ in range(200):
        limiter.on_success()
    assert limiter.limit == 6


def test_history_is_recorded_for_charting():
    clock = FakeClock()
    limiter = AdaptiveLimiter(limit=8, monotonic=clock)
    clock.now = 1.0
    limiter.on_throttle()
    assert len(limiter.stats.history) >= 2
    assert limiter.stats.decreases == 1


async def test_static_limiter_caps_concurrent_entries():
    limiter = StaticLimiter(3)
    peak = 0
    current = 0

    async def worker():
        nonlocal peak, current
        async with limiter.slot():
            current += 1
            peak = max(peak, current)
            await asyncio.sleep(0.01)
            current -= 1

    await asyncio.gather(*(worker() for _ in range(12)))
    assert peak <= 3


async def test_slot_releases_when_the_body_raises():
    limiter = StaticLimiter(1)

    for _ in range(3):
        try:
            async with limiter.slot():
                raise ValueError("boom")
        except ValueError:
            pass

    assert limiter.in_flight == 0, "a leaked slot deadlocks the whole run"


async def test_raising_the_limit_wakes_blocked_waiters():
    """After an increase, newly-available slots must actually admit someone —
    notify(1) would leave capacity idle behind sleeping waiters."""
    limiter = AdaptiveLimiter(limit=1, min_limit=1, max_limit=8)
    started = asyncio.Event()
    admitted = []

    async def blocker():
        async with limiter.slot():
            started.set()
            await asyncio.sleep(0.2)

    async def waiter(n: int):
        async with limiter.slot():
            admitted.append(n)

    task = asyncio.create_task(blocker())
    await started.wait()

    waiters = [asyncio.create_task(waiter(i)) for i in range(3)]
    await asyncio.sleep(0.01)
    assert admitted == [], "limit is 1 and it is held"

    limiter.on_success()  # limit -> 2, must wake a waiter
    await asyncio.sleep(0.05)
    assert len(admitted) >= 1

    await asyncio.gather(task, *waiters)
