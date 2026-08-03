"""Retry policy.

``sleep``, ``clock`` and ``rng`` are injected throughout so no test actually
waits. A retry suite that sleeps for real is one that gets marked slow and
then stops being run.
"""

from __future__ import annotations

import asyncio
import random

import pytest

from llm.faults import (
    DeadlineExceededFault,
    MalformedRequestFault,
    TerminalFault,
    ThrottleFault,
    UpstreamFault,
)
from llm.retry import RetryPolicy


class FakeClock:
    """Monotonic clock that advances only when we tell it to."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def recording_sleep(clock: FakeClock | None = None):
    """A ``sleep`` that records instead of waiting, advancing ``clock``."""
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        if clock is not None:
            clock.advance(seconds)

    return sleep, slept


def failing_times(count: int, fault_factory=lambda: ThrottleFault("429", http_status=429)):
    """An operation that fails ``count`` times, then returns its call count."""
    state = {"calls": 0}

    async def operation():
        state["calls"] += 1
        if state["calls"] <= count:
            raise fault_factory()
        return state["calls"]

    operation.state = state  # type: ignore[attr-defined]
    return operation


async def test_retries_then_succeeds():
    policy = RetryPolicy(max_attempts=4, deadline_s=None, base_delay_s=0.0)
    sleep, slept = recording_sleep()
    operation = failing_times(2)

    outcome = await policy.run(operation, sleep=sleep)

    assert outcome.value == 3
    assert outcome.attempts == 3
    assert outcome.retried is True
    assert len(outcome.faults) == 2
    assert len(slept) == 2


async def test_success_first_time_does_not_sleep():
    policy = RetryPolicy()
    sleep, slept = recording_sleep()

    outcome = await policy.run(failing_times(0), sleep=sleep)

    assert outcome.attempts == 1
    assert outcome.retried is False
    assert slept == []


@pytest.mark.parametrize(
    "fault_factory",
    [
        lambda: MalformedRequestFault("400", http_status=400),
        lambda: TerminalFault("who knows"),
    ],
)
async def test_non_retryable_faults_are_attempted_exactly_once(fault_factory):
    policy = RetryPolicy(max_attempts=5, deadline_s=None)
    sleep, slept = recording_sleep()
    operation = failing_times(99, fault_factory)

    with pytest.raises(type(fault_factory())):
        await policy.run(operation, sleep=sleep)

    # The assertion that matters: the underlying call happened once. Retrying
    # a 400 produces the identical 400 forever.
    assert operation.state["calls"] == 1
    assert slept == []


async def test_gives_up_after_max_attempts():
    policy = RetryPolicy(max_attempts=3, deadline_s=None, base_delay_s=0.0)
    sleep, slept = recording_sleep()
    operation = failing_times(99)

    with pytest.raises(ThrottleFault):
        await policy.run(operation, sleep=sleep)

    assert operation.state["calls"] == 3
    assert len(slept) == 2  # no sleep after the final failure


async def test_deadline_trips_before_attempts_are_exhausted():
    clock = FakeClock()
    sleep, slept = recording_sleep(clock)
    # Attempts alone would allow 10; the deadline should stop it far sooner.
    policy = RetryPolicy(
        max_attempts=10, deadline_s=5.0, base_delay_s=2.0, max_delay_s=2.0
    )
    operation = failing_times(99)

    with pytest.raises(DeadlineExceededFault) as excinfo:
        await policy.run(
            operation, sleep=sleep, clock=clock, rng=random.Random(0)
        )

    assert operation.state["calls"] < 10
    assert clock.now < 5.0
    # The fault that actually caused the give-up is preserved for the record.
    assert isinstance(excinfo.value.__cause__, ThrottleFault)


async def test_retry_after_is_honoured_verbatim():
    policy = RetryPolicy(max_attempts=3, deadline_s=None, max_delay_s=1.0)
    sleep, slept = recording_sleep()

    async def operation():
        raise ThrottleFault("429", http_status=429, retry_after_s=17.0)

    with pytest.raises(ThrottleFault):
        await policy.run(operation, sleep=sleep)

    # Server guidance overrides our own ceiling: it knows something we do not.
    assert slept == [17.0, 17.0]


def test_backoff_is_full_jitter_within_the_growing_ceiling():
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=8.0)
    rng = random.Random(1234)

    for attempt, ceiling in [(1, 1.0), (2, 2.0), (3, 4.0), (4, 8.0), (5, 8.0)]:
        samples = [policy.backoff_for(attempt, None, rng) for _ in range(200)]
        assert all(0.0 <= s <= ceiling for s in samples)
        # Full jitter, not equal jitter: the low end must be reachable, which
        # is what decorrelates a fleet that all failed at the same instant.
        assert min(samples) < ceiling * 0.25


async def test_attempt_counts_are_per_request_under_concurrency():
    """Ten concurrent requests, each with its own failure count.

    This is the test that would have caught attempt state kept in a
    ``threading.local`` (shared across tasks on one thread) or read back from
    a ``ContextVar`` after ``gather`` (mutations never propagate out). Both
    misattribute one request's attempts to another, silently.
    """
    policy = RetryPolicy(max_attempts=8, deadline_s=None, base_delay_s=0.0)
    sleep, _ = recording_sleep()
    planned_failures = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]

    outcomes = await asyncio.gather(
        *(policy.run(failing_times(n), sleep=sleep) for n in planned_failures)
    )

    assert [o.attempts for o in outcomes] == [n + 1 for n in planned_failures]
    assert [len(o.faults) for o in outcomes] == planned_failures


async def test_cancellation_is_not_swallowed():
    """``CancelledError`` must propagate, not be classified as a fault."""
    policy = RetryPolicy(max_attempts=5, deadline_s=None, base_delay_s=0.0)

    async def operation():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await policy.run(operation, sleep=recording_sleep()[0])


async def test_faults_are_recorded_in_order_for_the_ledger():
    policy = RetryPolicy(max_attempts=4, deadline_s=None, base_delay_s=0.0)
    sleep, _ = recording_sleep()
    sequence = [ThrottleFault("429", http_status=429), UpstreamFault("503", http_status=503)]
    state = {"calls": 0}

    async def operation():
        if state["calls"] < len(sequence):
            fault = sequence[state["calls"]]
            state["calls"] += 1
            raise fault
        return "ok"

    outcome = await policy.run(operation, sleep=sleep)

    assert outcome.value == "ok"
    assert [f.http_status for f in outcome.faults] == [429, 503]


def test_invalid_policy_is_rejected_at_construction():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay_s=-1.0)
