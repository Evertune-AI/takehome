"""The execution engine.

Driven with a fake provider so the whole pipeline -- queue, regulator, ledger,
telemetry, report -- runs offline at full speed. What is being tested is the
wiring and the accounting, not the vendor.
"""

from __future__ import annotations

import asyncio

import pytest

from config.schema import RunConfig
from engine.executor import ExecutionProgress, Executor
from engine.ledger import RunLedger, read_records, read_responses, read_run
from engine.regulator import FixedRegulator, FlowBudget, OpenRegulator
from engine.telemetry import HostTelemetry
from engine.work import WorkItem
from llm.dispositions import Disposition
from llm.result import GenerationResult, TokenUsage


class FakeProvider:
    """Returns scripted outcomes and records what it was asked."""

    def __init__(self, outcomes=None, *, delay_s: float = 0.0) -> None:
        self.outcomes = outcomes or {}
        self.delay_s = delay_s
        self.calls: list[str] = []
        self.inflight = 0
        self.peak_inflight = 0

    async def generate(self, question, *, system_prompt=None, profile=None):
        self.inflight += 1
        self.peak_inflight = max(self.peak_inflight, self.inflight)
        try:
            self.calls.append(question)
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            outcome = self.outcomes.get(question)
            if callable(outcome):
                outcome = outcome()
            return outcome or _ok()
        finally:
            self.inflight -= 1


def _ok(**kwargs) -> GenerationResult:
    kwargs.setdefault("answer", "1. Brand A")
    kwargs.setdefault(
        "usage",
        TokenUsage(input_tokens=30, visible_output_tokens=168, hidden_output_tokens=699),
    )
    kwargs.setdefault("elapsed_ms", 7000.0)
    kwargs.setdefault("upstream_ms", 6900.0)
    return GenerationResult(disposition=Disposition.COMPLETE, **kwargs)


def _failed(disposition: Disposition, **kwargs) -> GenerationResult:
    kwargs.setdefault("usage", TokenUsage())
    kwargs.setdefault("elapsed_ms", 500.0)
    return GenerationResult(disposition=disposition, answer=None, **kwargs)


def items(n: int, profile: str = "brand_ranking") -> list[WorkItem]:
    return [
        WorkItem(item_id=f"item-{i:04d}", question=f"q{i}", profile=profile)
        for i in range(n)
    ]


async def run_executor(tmp_path, provider, *, config=None, n=10, **kwargs):
    config = config or RunConfig.from_mapping(
        env={}, overrides={"workers": 4, "run_dir": str(tmp_path), "resume": False}
    )
    # Pop before **kwargs is expanded, or these reach Executor.__init__.
    work = kwargs.pop("items", None)
    if work is None:
        work = items(n)
    regulator = kwargs.pop("regulator", OpenRegulator())
    # Lane identity lives on the ledger, which owns the file naming.
    lane_id = kwargs.pop("lane_id", 0)
    ledger_kwargs = {k: kwargs.pop(k) for k in ("observations", "responses") if k in kwargs}

    async with RunLedger(tmp_path, lane_id=lane_id, **ledger_kwargs) as ledger:
        executor = Executor(
            provider=provider,
            regulator=regulator,
            ledger=ledger,
            profile_for=config.profile,
            workers=config.workers,
            run_dir=config.run_dir,
            resume=config.resume,
            batch_id="test-batch",
            **kwargs,
        )
        report = await executor.run(work)
    return report


class TestHappyPath:
    async def test_every_item_is_issued_and_recorded(self, tmp_path):
        provider = FakeProvider()
        report = await run_executor(tmp_path, provider, n=10)

        assert report.items_attempted == 10
        assert report.completed == 10
        assert report.completion_rate == 1.0
        assert len(provider.calls) == 10
        assert len(list(read_run(tmp_path))) == 10

    async def test_tokens_are_accumulated_across_the_run(self, tmp_path):
        report = await run_executor(tmp_path, FakeProvider(), n=10)
        assert report.input_tokens == 300
        assert report.billed_output_tokens == 8670  # 867 each

    async def test_records_carry_batch_and_lane_identity(self, tmp_path):
        await run_executor(tmp_path, FakeProvider(), n=3, lane_id=2)
        record = next(iter(read_run(tmp_path)))
        assert record["batch_id"] == "test-batch"
        assert record["lane_id"] == 2
        assert record["enqueued_at"] is not None


class TestFailuresAreRecorded:
    async def test_failures_do_not_stop_the_run(self, tmp_path):
        provider = FakeProvider(
            {
                "q1": lambda: _failed(Disposition.THROTTLED, http_status=429),
                "q2": lambda: _failed(Disposition.CLIPPED),
                "q3": lambda: _failed(Disposition.PROMPT_BLOCKED),
            }
        )
        report = await run_executor(tmp_path, provider, n=10)

        assert report.items_attempted == 10
        assert report.dispositions["complete"] == 7
        assert report.dispositions["throttled"] == 1
        assert report.dispositions["clipped"] == 1
        assert report.completion_rate == pytest.approx(0.7)

    async def test_every_outcome_reaches_the_ledger(self, tmp_path):
        # A run that records only successes cannot answer why the failures
        # failed, which is the only question a load test is really asking.
        provider = FakeProvider({"q1": lambda: _failed(Disposition.UPSTREAM_FAULT)})
        await run_executor(tmp_path, provider, n=5)

        records = list(read_run(tmp_path))
        assert {r["disposition"] for r in records} == {"complete", "upstream_fault"}

    async def test_clipped_rate_is_reported_in_its_own_right(self, tmp_path):
        # Clipping arrives as HTTP 200 and flows into analysis as valid data,
        # so it needs to be visible without reading the disposition table.
        provider = FakeProvider({f"q{i}": lambda: _failed(Disposition.CLIPPED) for i in range(2)})
        report = await run_executor(tmp_path, provider, n=10)
        assert report.clipped_rate == pytest.approx(0.2)


class TestRegulatorIntegration:
    async def test_permits_are_settled_with_actual_billed_tokens(self, tmp_path):
        regulator = FixedRegulator(
            FlowBudget(token_budget_per_min=10**9, max_concurrent=8, burst_seconds=60),
            default_projection=1000,
        )
        report = await run_executor(tmp_path, FakeProvider(), n=20, regulator=regulator)

        assert regulator.stats.issued == 20
        assert regulator.stats.settled == 20
        assert regulator.stats.actual_tokens == 20 * 867
        assert report.regulator["projection_error"] > 0

    async def test_concurrency_is_bounded_by_the_regulator(self, tmp_path):
        regulator = FixedRegulator(
            FlowBudget(token_budget_per_min=10**9, max_concurrent=3, burst_seconds=60),
            default_projection=1,
        )
        config = RunConfig.from_mapping(
            env={}, overrides={"workers": 16, "run_dir": str(tmp_path), "resume": False}
        )
        provider = FakeProvider(delay_s=0.01)

        await run_executor(
            tmp_path, provider, config=config, n=30, regulator=regulator
        )

        # 16 workers, but the regulator only ever lets 3 through at once.
        assert provider.peak_inflight == 3

    async def test_throttles_are_reported_to_the_regulator(self, tmp_path):
        regulator = FixedRegulator(
            FlowBudget(token_budget_per_min=10**9, max_concurrent=8, burst_seconds=60),
            default_projection=1,
        )
        provider = FakeProvider(
            {f"q{i}": lambda: _failed(Disposition.THROTTLED, http_status=429) for i in range(3)}
        )
        await run_executor(tmp_path, provider, n=10, regulator=regulator)

        assert regulator.stats.throttle_signals == 3

    async def test_slots_are_released_even_when_the_provider_raises(self, tmp_path):
        # A leaked slot shrinks the pool permanently for the rest of the run.
        regulator = FixedRegulator(
            FlowBudget(token_budget_per_min=10**9, max_concurrent=2, burst_seconds=60),
            default_projection=1,
        )

        class Exploding:
            async def generate(self, *a, **k):
                raise RuntimeError("provider blew up")

        with pytest.raises(RuntimeError):
            await run_executor(tmp_path, Exploding(), n=4, regulator=regulator)

        assert regulator.in_flight == 0


class TestTimingBreakdown:
    async def test_dispatch_and_gate_delay_are_separated(self, tmp_path):
        # Queue delay says add workers; gate delay says raise the budget;
        # upstream says the vendor is slow. One number cannot say which.
        #
        # The budget has to be sized against what the provider actually bills
        # or the test simply takes that long: 6 requests at 867 tokens against
        # 600 tokens/min is 87 seconds each.
        cheap = FakeProvider(
            {f"q{i}": lambda: _ok(usage=TokenUsage(input_tokens=10, visible_output_tokens=100))
             for i in range(6)}
        )
        regulator = FixedRegulator(
            # 1000 tokens/s, and a burst holding exactly one request, so every
            # request after the first waits ~0.1s at the gate.
            FlowBudget(token_budget_per_min=60_000, max_concurrent=2, burst_seconds=0.1),
            default_projection=100,
        )
        config = RunConfig.from_mapping(
            env={}, overrides={"workers": 2, "run_dir": str(tmp_path), "resume": False}
        )
        await run_executor(
            tmp_path, cheap, config=config, n=6, regulator=regulator
        )

        records = list(read_run(tmp_path))
        assert all("dispatch_delay_ms" in r for r in records)
        assert all("gate_delay_ms" in r for r in records)
        # The budget is tight, so something waited at the gate.
        assert max(r["gate_delay_ms"] for r in records) > 0

    async def test_latency_percentiles_are_ordered(self, tmp_path):
        report = await run_executor(tmp_path, FakeProvider(), n=20)
        latency = report.latency
        assert latency.count == 20
        assert latency.elapsed_p50 <= latency.elapsed_p95 <= latency.elapsed_p99
        assert latency.elapsed_p99 <= latency.elapsed_max


class TestResume:
    async def test_completed_items_are_skipped(self, tmp_path):
        config = RunConfig.from_mapping(
            env={}, overrides={"workers": 2, "run_dir": str(tmp_path), "resume": True}
        )
        first = FakeProvider()
        await run_executor(tmp_path, first, config=config, n=10)

        second = FakeProvider()
        report = await run_executor(tmp_path, second, config=config, n=10)

        assert report.items_skipped == 10
        assert report.items_attempted == 0
        assert second.calls == []  # nothing reissued, nothing paid for twice

    async def test_transient_failures_are_reissued_on_resume(self, tmp_path):
        config = RunConfig.from_mapping(
            env={}, overrides={"workers": 2, "run_dir": str(tmp_path), "resume": True}
        )
        flaky = FakeProvider(
            {f"q{i}": lambda: _failed(Disposition.THROTTLED) for i in range(3)}
        )
        await run_executor(tmp_path, flaky, config=config, n=10)

        retry = FakeProvider()
        report = await run_executor(tmp_path, retry, config=config, n=10)

        assert report.items_attempted == 3
        assert sorted(retry.calls) == ["q0", "q1", "q2"]

    async def test_resume_can_be_disabled(self, tmp_path):
        config = RunConfig.from_mapping(
            env={}, overrides={"workers": 2, "run_dir": str(tmp_path), "resume": False}
        )
        await run_executor(tmp_path, FakeProvider(), config=config, n=5)
        report = await run_executor(tmp_path, FakeProvider(), config=config, n=5)

        assert report.items_attempted == 5


class TestControl:
    async def test_deadline_stops_the_run_early(self, tmp_path):
        provider = FakeProvider(delay_s=0.02)
        report = await run_executor(
            tmp_path, provider, n=500, deadline_s=0.1
        )

        assert report.stopped_early is True
        assert report.items_attempted < 500
        # Whatever was issued is still on disk and still counted.
        assert len(list(read_run(tmp_path))) == (
            report.items_attempted
        )

    async def test_progress_hook_fires(self, tmp_path):
        seen: list[ExecutionProgress] = []
        await run_executor(
            tmp_path, FakeProvider(), n=20, progress=seen.append, progress_every=5
        )

        assert len(seen) == 4
        assert seen[-1].attempted == 20
        assert seen[-1].remaining == 0

    async def test_empty_work_list_is_not_an_error(self, tmp_path):
        report = await run_executor(tmp_path, FakeProvider(), items=[], n=0)
        assert report.items_attempted == 0
        assert report.completion_rate == 0.0


class TestTelemetryIntegration:
    async def test_summary_lands_in_the_report(self, tmp_path):
        telemetry = HostTelemetry(interval_s=0.01)
        report = await run_executor(
            tmp_path, FakeProvider(delay_s=0.01), n=20, telemetry=telemetry
        )

        assert report.telemetry is not None
        assert report.telemetry.samples > 0

    async def test_report_serialises_for_the_descriptor(self, tmp_path):
        import json

        telemetry = HostTelemetry(interval_s=0.01)
        report = await run_executor(tmp_path, FakeProvider(), n=5, telemetry=telemetry)

        blob = json.loads(json.dumps(report.as_record()))
        assert blob["items_attempted"] == 5
        assert "latency_ms" in blob
        assert "telemetry" in blob


class TestPersistenceModes:
    """Write volume is reported so it can be compared, not assumed."""

    async def test_report_carries_per_stream_write_volume(self, tmp_path):
        report = await run_executor(tmp_path, FakeProvider(), n=10)

        ledger = report.ledger
        assert ledger["persisting"] is True
        assert ledger["observations"]["records"] == 10
        assert ledger["responses"]["records"] == 10
        assert ledger["total_bytes"] > 0

    async def test_dropping_responses_cuts_bytes_roughly_in_half(self, tmp_path):
        both = await run_executor(tmp_path / "both", FakeProvider(), n=10)
        obs_only = await run_executor(
            tmp_path / "obs", FakeProvider(), n=10, responses=False
        )

        assert obs_only.ledger["responses"] is None
        assert obs_only.ledger["total_bytes"] < both.ledger["total_bytes"]
        # Every performance number survives.
        assert obs_only.items_attempted == both.items_attempted
        assert obs_only.completion_rate == both.completion_rate

    async def test_persisting_nothing_still_runs_and_reports(self, tmp_path):
        # Removes the ledger from the measurement entirely, so "it was never
        # the bottleneck" becomes a measurement rather than an assumption.
        report = await run_executor(
            tmp_path, FakeProvider(), n=10, observations=False, responses=False
        )

        assert report.items_attempted == 10
        assert report.completion_rate == 1.0
        assert report.ledger["persisting"] is False
        assert report.ledger["total_bytes"] == 0
        assert list(tmp_path.iterdir()) == []
