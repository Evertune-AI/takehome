"""Retry policy. Time is injected so these are instant and deterministic."""

from __future__ import annotations

import random

import pytest

from llm.errors import RetryableError, TerminalError
from llm.retry import RetryPolicy, capture_retries, with_retries


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


async def test_succeeds_first_try_reports_one_attempt():
    clock = Clock()

    async def fn():
        return "ok"

    result, attempts = await with_retries(fn, RetryPolicy(), sleep=clock.sleep, monotonic=clock.monotonic)
    assert (result, attempts) == ("ok", 1)
    assert clock.slept == []


async def test_retries_then_succeeds():
    clock = Clock()
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableError("429", status_code=429)
        return "ok"

    result, attempts = await with_retries(
        fn, RetryPolicy(max_attempts=5), sleep=clock.sleep, monotonic=clock.monotonic,
        rng=random.Random(0),
    )
    assert result == "ok"
    assert attempts == 3
    assert len(clock.slept) == 2


async def test_terminal_errors_are_never_retried():
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise TerminalError("400", status_code=400)

    with pytest.raises(TerminalError):
        await with_retries(fn, RetryPolicy(max_attempts=5))
    assert calls["n"] == 1


async def test_wall_clock_budget_stops_before_sleeping_past_it():
    """Never sleep into a deadline you already know you will miss."""
    clock = Clock()
    clock.now = 0.0

    async def fn():
        raise RetryableError("503", status_code=503)

    policy = RetryPolicy(max_attempts=100, max_elapsed_s=1.0, base_delay_s=10.0, max_delay_s=10.0)
    with pytest.raises(RetryableError):
        await with_retries(
            fn, policy, sleep=clock.sleep, monotonic=clock.monotonic, rng=random.Random(1)
        )
    assert clock.now <= 1.0, "must not sleep past the budget"


def test_retry_after_is_honored_and_capped():
    policy = RetryPolicy(max_retry_after_s=30.0)
    assert policy.delay_for(1, retry_after=7.5) == 7.5
    assert policy.delay_for(1, retry_after=9999.0) == 30.0, "a hostile Retry-After must not hang us"


def test_backoff_is_bounded_by_max_delay():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=8.0)
    rng = random.Random(0)
    for attempt in range(1, 12):
        assert 0.0 <= policy.delay_for(attempt, None, rng) <= 8.0


def test_full_jitter_spreads_across_the_window():
    """Partial jitter leaves correlated clients retrying in a synchronised
    pulse; full jitter is why the delay is uniform over [0, ceiling]."""
    policy = RetryPolicy(base_delay_s=4.0, max_delay_s=4.0)
    rng = random.Random(7)
    samples = [policy.delay_for(1, None, rng) for _ in range(400)]
    assert min(samples) < 0.5
    assert max(samples) > 3.5
    assert 1.5 < sum(samples) / len(samples) < 2.5


async def test_capture_retries_records_each_failed_attempt():
    clock = Clock()
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RetryableError("throttled", status_code=429)
        if calls["n"] == 2:
            raise RetryableError("unavailable", status_code=503)
        return "ok"

    with capture_retries() as events:
        await with_retries(
            fn, RetryPolicy(max_attempts=4), sleep=clock.sleep,
            monotonic=clock.monotonic, rng=random.Random(3),
        )

    assert [e.status_code for e in events] == [429, 503]
    assert all(e.delay_s >= 0 for e in events)


async def test_capture_retries_is_empty_on_clean_calls():
    async def fn():
        return "ok"

    with capture_retries() as events:
        await with_retries(fn, RetryPolicy())
    assert events == []
