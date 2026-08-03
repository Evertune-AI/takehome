"""Admission control.

Rate-limiter behaviour is tested against a virtual clock: real sleeping would
make the suite take minutes to assert something that is pure arithmetic, and a
slow suite stops being run. Admission is serialised behind a lock, so only one
task sleeps in the bucket at a time and the virtual clock cannot be advanced
by two tasks at once.
"""

from __future__ import annotations

import asyncio

import pytest

from engine.regulator import (
    FixedRegulator,
    FlowBudget,
    RegulatorError,
    ProfileProjector,
    FlowRegulator,
    OpenRegulator,
)


class VirtualTime:
    """A clock that advances only when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)  # give other tasks a turn


def make_regulator(
    *,
    tokens_per_min: int = 600,
    max_concurrent: int = 100,
    burst_seconds: float = 1.0,
    default_projection: int = 10,
    virtual: VirtualTime | None = None,
) -> tuple[FixedRegulator, VirtualTime]:
    time_source = virtual or VirtualTime()
    regulator = FixedRegulator(
        FlowBudget(
            token_budget_per_min=tokens_per_min,
            max_concurrent=max_concurrent,
            burst_seconds=burst_seconds,
        ),
        default_projection=default_projection,
        clock=time_source.clock,
        sleep=time_source.sleep,
    )
    return regulator, time_source


class TestBudgetArithmetic:
    def test_derived_rate_and_capacity(self):
        budget = FlowBudget(
            token_budget_per_min=600, max_concurrent=8, burst_seconds=10.0
        )
        assert budget.tokens_per_second == pytest.approx(10.0)
        assert budget.capacity == pytest.approx(100.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"token_budget_per_min": 0, "max_concurrent": 1},
            {"token_budget_per_min": 100, "max_concurrent": 0},
            {"token_budget_per_min": 100, "max_concurrent": 1, "burst_seconds": 0},
        ],
    )
    def test_invalid_budgets_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            FlowBudget(**kwargs)

    def test_fixed_regulator_satisfies_the_protocol(self):
        regulator, _ = make_regulator()
        assert isinstance(regulator, FlowRegulator)
        assert isinstance(OpenRegulator(), FlowRegulator)


class TestTokenBudget:
    async def test_burst_is_admitted_without_delay(self):
        # 600/min = 10/s, 1s burst = capacity 10. Ten 1-token requests fit.
        regulator, time_source = make_regulator(default_projection=1)

        for _ in range(10):
            permit = await regulator.reserve("p")
            regulator.settle(permit, 0)  # bill nothing, so no refill pressure

        assert time_source.now == 0.0

    async def test_budget_paces_requests_beyond_the_burst(self):
        regulator, time_source = make_regulator(
            tokens_per_min=600, burst_seconds=1.0, default_projection=10
        )

        # Capacity is 10 tokens; each request projects 10 and bills 10, so
        # after the first, each must wait a full second of refill.
        for _ in range(4):
            permit = await regulator.reserve("p")
            regulator.settle(permit, 10)

        assert time_source.now == pytest.approx(3.0)

    async def test_gate_delay_is_recorded_separately_from_request_time(self):
        # The whole point: "slow" must distinguish the vendor from our own
        # admission control. A gate delay folded into latency makes every
        # capacity conclusion unsound.
        regulator, _ = make_regulator(
            tokens_per_min=600, burst_seconds=1.0, default_projection=10
        )

        first = await regulator.reserve("p")
        regulator.settle(first, 10)
        second = await regulator.reserve("p")

        assert first.gate_delay_ms == pytest.approx(0.0)
        assert second.gate_delay_ms == pytest.approx(1000.0)
        assert regulator.stats.max_gate_delay_ms == pytest.approx(1000.0)

    async def test_oversized_request_is_admitted_rather_than_deadlocking(self):
        # A single request larger than the entire bucket must still run.
        regulator, _ = make_regulator(
            tokens_per_min=600, burst_seconds=1.0, default_projection=10
        )
        permit = await regulator.reserve("p", projected_output_tokens=10_000)
        assert permit.projected_output_tokens == 10_000
        regulator.settle(permit, 10_000)

    async def test_zero_projection_is_rejected(self):
        regulator, _ = make_regulator()
        with pytest.raises(RegulatorError):
            await regulator.reserve("p", projected_output_tokens=0)

    async def test_float_dust_does_not_stall_admission(self):
        """Regression: a deficit of femtotokens must not spin forever.

        Settling over-projections repeatedly leaves the balance a hair below
        the next request's cost -- observed at 199.99999999999994 against a
        projection of 200. The deficit then computes a sleep too small to
        advance any clock, ``_replenish`` sees no elapsed time and returns
        without adding tokens, and the loop spins. Because it spins while
        holding the admission lock, every other request queues behind it:
        under a real clock a pinned core with stalled admission, under the
        harness's virtual clock a hard deadlock of the whole pipeline.
        """
        regulator, _ = make_regulator(
            tokens_per_min=60_000, burst_seconds=5.0, default_projection=1000
        )

        for i in range(40):
            try:
                permit = await asyncio.wait_for(regulator.reserve("p"), timeout=2.0)
            except asyncio.TimeoutError:  # pragma: no cover - failure path
                pytest.fail(
                    f"admission stalled at request {i} with "
                    f"{regulator.available_tokens!r} tokens available"
                )
            regulator.settle(permit, 200)  # actual far below the projection


class TestReconciliation:
    async def test_over_projection_is_refunded(self):
        regulator, _ = make_regulator(
            tokens_per_min=600, burst_seconds=1.0, default_projection=10
        )
        before = regulator.available_tokens

        permit = await regulator.reserve("p")
        regulator.settle(permit, 2)  # projected 10, actually cost 2

        assert regulator.available_tokens == pytest.approx(before - 2)

    async def test_under_projection_is_charged_and_may_go_negative(self):
        # Forgiving an overspend would let the long-run rate exceed the
        # configured budget by the average projection error.
        regulator, _ = make_regulator(
            tokens_per_min=600, burst_seconds=1.0, default_projection=10
        )

        permit = await regulator.reserve("p")
        regulator.settle(permit, 50)

        assert regulator.available_tokens < 0

    async def test_settling_twice_is_an_error(self):
        regulator, _ = make_regulator()
        permit = await regulator.reserve("p")
        regulator.settle(permit, 1)
        with pytest.raises(RegulatorError, match="already settled"):
            regulator.settle(permit, 1)

    async def test_failed_requests_still_settle_and_release_the_slot(self):
        regulator, _ = make_regulator(max_concurrent=1)

        permit = await regulator.reserve("p")
        regulator.settle(permit, 0)  # request failed, nothing billed

        # If the slot leaked, this would block forever.
        second = await asyncio.wait_for(regulator.reserve("p"), timeout=1.0)
        regulator.settle(second, 0)

    async def test_projection_error_is_reported(self):
        regulator, _ = make_regulator(default_projection=100)
        for _ in range(4):
            permit = await regulator.reserve("p")
            regulator.settle(permit, 200)

        # Systematically under-projecting by 2x means we spend at twice the
        # rate the budget nominally permits.
        assert regulator.stats.projection_error == pytest.approx(2.0)


class TestConcurrencyBound:
    async def test_bound_is_reached_and_never_exceeded(self):
        limit = 8
        regulator = FixedRegulator(
            FlowBudget(
                token_budget_per_min=10**9,
                max_concurrent=limit,
                burst_seconds=60.0,
            ),
            default_projection=1,
        )
        state = {"inflight": 0, "peak": 0}
        release = asyncio.Event()

        async def worker() -> None:
            permit = await regulator.reserve("p")
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
            try:
                await release.wait()
            finally:
                state["inflight"] -= 1
                regulator.settle(permit, 1)

        tasks = [asyncio.create_task(worker()) for _ in range(24)]

        async def saturated() -> None:
            while state["inflight"] < limit:
                await asyncio.sleep(0)

        await asyncio.wait_for(saturated(), timeout=2.0)
        for _ in range(20):  # let any over-admission surface
            await asyncio.sleep(0)

        # Both halves matter: == proves the bound is actually reached rather
        # than the regulator serialising work, <= proves it holds.
        assert state["peak"] == limit
        assert state["peak"] <= limit

        release.set()
        await asyncio.gather(*tasks)
        assert state["inflight"] == 0
        assert regulator.in_flight == 0

    async def test_cancellation_while_queued_refunds_tokens(self):
        # Otherwise the budget leaks on every cancellation and the run
        # gradually throttles itself for reasons nothing explains.
        regulator, _ = make_regulator(
            tokens_per_min=10**9, max_concurrent=1, burst_seconds=60.0,
            default_projection=100,
        )
        held = await regulator.reserve("p")
        before = regulator.available_tokens

        queued = asyncio.create_task(regulator.reserve("p"))
        for _ in range(10):
            await asyncio.sleep(0)
        assert regulator.available_tokens == pytest.approx(before - 100)

        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued

        assert regulator.available_tokens == pytest.approx(before)
        regulator.settle(held, 0)


class TestProfileProjector:
    def test_default_until_there_is_enough_evidence(self):
        projector = ProfileProjector(600, min_samples=16)
        assert projector.projected() == 600

        for _ in range(15):
            projector.observe(100)
        assert projector.projected() == 600  # still below the threshold

        projector.observe(100)
        assert projector.projected() == 100

    def test_tracks_the_upper_quantile_not_the_mean(self):
        # Under-projecting overspends the budget silently; over-projecting
        # merely idles capacity and is visible. The asymmetry is why p95.
        projector = ProfileProjector(600, min_samples=10, quantile=0.95)
        sample = [100] * 90 + [2000] * 10
        for value in sample:
            projector.observe(value)

        mean = sum(sample) / len(sample)
        assert mean == pytest.approx(290.0)
        # The tail, not the average. Budgeting at the mean here would
        # under-reserve for one request in ten by a factor of seven.
        assert projector.projected() == 2000

    def test_window_evicts_stale_observations(self):
        projector = ProfileProjector(600, window=50, min_samples=10)
        for _ in range(50):
            projector.observe(100)
        assert projector.projected() == 100

        for _ in range(50):
            projector.observe(900)
        assert projector.projected() == 900
        assert projector.samples == 50

    def test_negative_observations_are_ignored(self):
        projector = ProfileProjector(600, min_samples=1)
        projector.observe(-5)
        assert projector.samples == 0

    @pytest.mark.parametrize("kwargs", [{"default_tokens": 0}, {"default_tokens": 10, "quantile": 1.5}])
    def test_invalid_configuration_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            ProfileProjector(**kwargs)

    async def test_projections_are_tracked_per_profile(self):
        regulator, _ = make_regulator(
            tokens_per_min=10**9, burst_seconds=60.0, default_projection=500
        )
        for _ in range(20):
            permit = await regulator.reserve("short")
            regulator.settle(permit, 50)

        assert regulator.projector_for("short").projected() == pytest.approx(50, abs=1)
        # An unrelated profile must not inherit it.
        assert regulator.projector_for("long").projected() == 500


class TestThrottleSignal:
    async def test_throttles_are_counted_not_inferred(self):
        # Reported explicitly by the provider: retries inside the permit have
        # already absorbed the individual 429s, so nothing observable reaches
        # the regulator by the time the request resolves.
        regulator, _ = make_regulator()
        regulator.on_throttle()
        regulator.on_throttle()
        assert regulator.stats.throttle_signals == 2


class TestOpenRegulator:
    async def test_admits_immediately_and_still_counts(self):
        regulator = OpenRegulator()
        permit = await regulator.reserve("p", 123)
        regulator.settle(permit, 456)

        assert permit.gate_delay_ms == 0.0
        assert regulator.stats.issued == 1
        assert regulator.stats.actual_tokens == 456
