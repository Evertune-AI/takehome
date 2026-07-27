"""Retry policy. Time is injected so these are instant and deterministic."""

from __future__ import annotations

import asyncio
import random

import pytest

from llm.errors import RetryableError, TerminalError
from llm.retry import RetryPolicy, outcome_of, with_retries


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

    result, outcome = await with_retries(
        fn, RetryPolicy(), sleep=clock.sleep, monotonic=clock.monotonic
    )
    assert (result, outcome.attempts) == ("ok", 1)
    assert outcome.events == ()
    assert clock.slept == []


async def test_retries_then_succeeds():
    clock = Clock()
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableError("429", status_code=429)
        return "ok"

    result, outcome = await with_retries(
        fn,
        RetryPolicy(max_attempts=5),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        rng=random.Random(0),
    )
    assert result == "ok"
    assert outcome.attempts == 3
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


def test_retry_after_is_honored_capped_and_jittered():
    policy = RetryPolicy(max_retry_after_s=30.0)
    rng = random.Random(11)

    # Never earlier than the server asked, never wildly later.
    delays = [policy.delay_for(1, retry_after=7.5, rng=rng) for _ in range(200)]
    assert min(delays) >= 7.5, "must not retry before the server said"
    assert max(delays) <= 7.5 * 1.25
    assert len(set(delays)) > 100, (
        "a Retry-After is the most correlated signal there is; without jitter "
        "every throttled client retries in the same instant"
    )

    capped = [policy.delay_for(1, retry_after=9999.0, rng=rng) for _ in range(50)]
    assert min(capped) >= 30.0
    assert max(capped) <= 37.5, "a hostile Retry-After must not hang us"


def test_backoff_is_bounded_by_max_delay():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=8.0)
    rng = random.Random(0)
    for attempt in range(1, 12):
        assert 0.0 <= policy.delay_for(attempt, None, rng) <= 8.0


def test_full_jitter_spreads_across_the_window():
    """Partial jitter leaves correlated clients retrying in a synchronized
    pulse; full jitter is why the delay is uniform over [0, ceiling]."""
    policy = RetryPolicy(base_delay_s=4.0, max_delay_s=4.0)
    rng = random.Random(7)
    samples = [policy.delay_for(1, None, rng) for _ in range(400)]
    assert min(samples) < 0.5
    assert max(samples) > 3.5
    assert 1.5 < sum(samples) / len(samples) < 2.5


async def test_outcome_records_each_failed_attempt():
    clock = Clock()
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RetryableError("throttled", status_code=429)
        if calls["n"] == 2:
            raise RetryableError("unavailable", status_code=503)
        return "ok"

    _, outcome = await with_retries(
        fn,
        RetryPolicy(max_attempts=4),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        rng=random.Random(3),
    )

    assert outcome.status_codes == [429, 503]
    assert outcome.attempts == 3
    assert outcome.retry_count == 2
    # Not `>= 0`, which every possible delay satisfies: assert the backoff was
    # actually recorded and matches the sleeps performed.
    assert outcome.backoff_s > 0
    assert abs(outcome.backoff_s - sum(clock.slept)) < 1e-9


async def test_outcome_is_empty_on_clean_calls():
    async def fn():
        return "ok"

    _, outcome = await with_retries(fn, RetryPolicy())
    assert outcome.events == ()
    assert outcome.retry_count == 0
    assert outcome.backoff_s == 0.0


async def test_exhausted_retries_attach_their_history_to_the_exception():
    """A failed request's attempt count is the number a load test most needs.

    It used to be dropped: the harness recorded every error as one attempt.
    """
    clock = Clock()

    async def fn():
        raise RetryableError("throttled", status_code=429)

    with pytest.raises(RetryableError) as excinfo:
        await with_retries(
            fn,
            RetryPolicy(max_attempts=3),
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            rng=random.Random(1),
        )

    outcome = outcome_of(excinfo.value)
    assert outcome.attempts == 3
    assert outcome.status_codes == [429, 429, 429]
    # The final attempt was not followed by a sleep, so it contributes no delay.
    assert outcome.events[-1].delay_s == 0.0


async def test_concurrent_requests_do_not_share_retry_history():
    """The reason the ContextVar was removed.

    A single `capture_retries()` around a gather merged every request's events
    into one list, because a task's context copies the binding and not the
    mutable list behind it. Returning the outcome makes this structural.
    """

    async def flaky(fails: int, code: int):
        n = {"i": 0}

        async def fn():
            n["i"] += 1
            if n["i"] <= fails:
                raise RetryableError("x", status_code=code)
            return code

        return await with_retries(fn, RetryPolicy(max_attempts=6, base_delay_s=0, max_delay_s=0))

    results = await asyncio.gather(flaky(2, 429), flaky(1, 503), flaky(0, 200))
    outcomes = [outcome for _, outcome in results]

    assert [o.retry_count for o in outcomes] == [2, 1, 0]
    assert outcomes[0].status_codes == [429, 429]
    assert outcomes[1].status_codes == [503]
    assert outcomes[2].status_codes == []
