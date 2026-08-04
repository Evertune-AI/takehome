"""The execution engine.

The single path every request takes, in production and under load alike. That
sameness is the point: a load test against a separate code path measures
something we do not ship, and the class of bug it misses is exactly the class
that matters -- a connection pool sized differently, a retry policy that is not
the real one, an error counted differently. Only the work source and the
recording differ between a production batch and a calibration run.

Per request the engine does five things, in this order, and the order is load
bearing:

1. Take it off the queue, recording how long it waited there.
2. Ask the regulator for a permit, recording how long *that* took separately.
3. Issue the request through the provider, which handles retry and
   classification.
4. Settle the permit against what was actually billed, whatever happened.
5. Write a record -- for failures too.

Steps 1 and 2 are separated on purpose. Queue delay means we do not have
enough workers; gate delay means our own budget held the request back; upstream
time is the vendor. Collapse them into one "latency" number and no capacity
conclusion drawn from it can be trusted, because the remedy for each is
different and the number cannot tell you which you need.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Awaitable, Callable, Iterable, Sequence

from llm.dispositions import Disposition
from llm.result import GenerationResult

from .ledger import RunLedger, completed_item_ids
from .regulator import FlowRegulator
from .telemetry import HostTelemetry, TelemetrySummary, percentile
from .work import WorkItem

ProgressHook = Callable[["ExecutionProgress"], None | Awaitable[None]]

#: Resolves a profile name to the request shaping for it. A callable rather
#: than a config object so this package stays below ``config`` in the
#: dependency order: config builds engine objects, never the reverse.
ProfileResolver = Callable[[str], Any]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


@dataclass(slots=True)
class ExecutionProgress:
    """Snapshot handed to the progress hook."""

    attempted: int
    total: int
    dispositions: Counter

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.attempted)


@dataclass(slots=True)
class LatencySummary:
    """Where the time went, split by cause rather than lumped together."""

    count: int = 0
    elapsed_p50: float = 0.0
    elapsed_p95: float = 0.0
    elapsed_p99: float = 0.0
    elapsed_max: float = 0.0
    upstream_p50: float = 0.0
    upstream_p95: float = 0.0
    dispatch_p95: float = 0.0
    gate_p95: float = 0.0

    @classmethod
    def of(
        cls,
        elapsed: list[float],
        upstream: list[float],
        dispatch: list[float],
        gate: list[float],
    ) -> "LatencySummary":
        if not elapsed:
            return cls()
        return cls(
            count=len(elapsed),
            elapsed_p50=percentile(elapsed, 0.50),
            elapsed_p95=percentile(elapsed, 0.95),
            elapsed_p99=percentile(elapsed, 0.99),
            elapsed_max=max(elapsed),
            upstream_p50=percentile(upstream, 0.50),
            upstream_p95=percentile(upstream, 0.95),
            dispatch_p95=percentile(dispatch, 0.95),
            gate_p95=percentile(gate, 0.95),
        )

    def as_record(self) -> dict[str, Any]:
        # asdict, not __dict__: this is a slots dataclass and has no __dict__.
        from dataclasses import asdict

        return {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in asdict(self).items()
        }


@dataclass(slots=True)
class TimeBreakdown:
    """Where the run's request-seconds went, in aggregate.

    Answers "are we orchestrating, writing, or waiting" with a number instead
    of an intuition. Sums across every request, so at concurrency N the total
    exceeds wall-clock by roughly N -- these are request-seconds, not clock
    seconds, and the shares are what matter.
    """

    waiting_upstream_ms: float = 0.0
    queued_for_worker_ms: float = 0.0
    gated_by_budget_ms: float = 0.0
    decoding_ms: float = 0.0
    writing_ms: float = 0.0
    #: Retry backoff plus our own code between the gate and the response.
    other_overhead_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.waiting_upstream_ms
            + self.queued_for_worker_ms
            + self.gated_by_budget_ms
            + self.decoding_ms
            + self.writing_ms
            + self.other_overhead_ms
        )

    def shares(self) -> dict[str, float]:
        total = self.total_ms or 1.0
        return {
            key: round(value / total, 6)
            for key, value in asdict_breakdown(self).items()
        }

    def as_record(self) -> dict[str, Any]:
        return {
            **{k: round(v, 3) for k, v in asdict_breakdown(self).items()},
            "total_ms": round(self.total_ms, 3),
            "shares": self.shares(),
        }


def asdict_breakdown(breakdown: "TimeBreakdown") -> dict[str, float]:
    from dataclasses import asdict

    return asdict(breakdown)


@dataclass(slots=True)
class ExecutionReport:
    """What a run did."""

    batch_id: str
    items_total: int = 0
    items_skipped: int = 0
    items_attempted: int = 0
    dispositions: Counter = field(default_factory=Counter)
    input_tokens: int = 0
    billed_output_tokens: int = 0
    cached_input_tokens: int = 0
    retried: int = 0
    duration_s: float = 0.0
    latency: LatencySummary = field(default_factory=LatencySummary)
    time_breakdown: TimeBreakdown = field(default_factory=TimeBreakdown)
    telemetry: TelemetrySummary | None = None
    regulator: dict[str, Any] = field(default_factory=dict)
    #: Bytes and record counts per stream. Reported so "was the ledger the
    #: bottleneck" is answered from a number rather than assumed either way.
    ledger: dict[str, Any] = field(default_factory=dict)
    stopped_early: bool = False

    @property
    def completed(self) -> int:
        return self.dispositions.get(Disposition.COMPLETE.value, 0)

    @property
    def completion_rate(self) -> float:
        """Share of *attempted* work that produced a usable answer.

        Attempted, not total, so a resumed run is not flattered by the
        successes an earlier run already banked.
        """
        if not self.items_attempted:
            return 0.0
        return self.completed / self.items_attempted

    @property
    def throughput_rps(self) -> float:
        if self.duration_s <= 0:
            return 0.0
        return self.items_attempted / self.duration_s

    @property
    def clipped_rate(self) -> float:
        """Truncated answers as a share of attempts.

        Tracked in its own right because a clipped ranking is not a failure
        that announces itself -- it arrives as HTTP 200 and flows into
        analysis as valid data.
        """
        if not self.items_attempted:
            return 0.0
        return self.dispositions.get(Disposition.CLIPPED.value, 0) / self.items_attempted

    def as_record(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "items_total": self.items_total,
            "items_skipped": self.items_skipped,
            "items_attempted": self.items_attempted,
            "dispositions": dict(self.dispositions),
            "completion_rate": round(self.completion_rate, 6),
            "clipped_rate": round(self.clipped_rate, 6),
            "throughput_rps": round(self.throughput_rps, 4),
            "duration_s": round(self.duration_s, 3),
            "input_tokens": self.input_tokens,
            "billed_output_tokens": self.billed_output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "retried": self.retried,
            "latency_ms": self.latency.as_record(),
            "time_breakdown": self.time_breakdown.as_record(),
            "telemetry": self.telemetry.as_record() if self.telemetry else None,
            "regulator": self.regulator,
            "ledger": self.ledger,
            "stopped_early": self.stopped_early,
        }


@dataclass(slots=True)
class _Envelope:
    """A queued item plus when it was queued."""

    item: WorkItem
    enqueued_at: float
    enqueued_wall: str


class Executor:
    """Saturating worker pool over a fixed work list.

    ``workers`` async tasks each pull from one queue until it is empty. A
    shared queue rather than static per-worker shards because per-request
    latency varies from under a second to tens of seconds, and static sharding
    leaves workers idle holding an unlucky slice while others still have work.
    """

    def __init__(
        self,
        *,
        provider: Any,
        regulator: FlowRegulator,
        ledger: RunLedger,
        profile_for: ProfileResolver,
        batch_id: str,
        workers: int = 8,
        run_dir: str | Path = "runs",
        resume: bool = True,
        telemetry: HostTelemetry | None = None,
        progress: ProgressHook | None = None,
        progress_every: int = 25,
        deadline_s: float | None = None,
    ) -> None:
        self._provider = provider
        self._regulator = regulator
        self._ledger = ledger
        self._profile_for = profile_for
        self._workers = max(1, workers)
        self._run_dir = Path(run_dir)
        self._resume = resume
        self._batch_id = batch_id
        self._telemetry = telemetry
        self._progress = progress
        self._progress_every = max(1, progress_every)
        self._deadline_s = deadline_s

        self._stop = asyncio.Event()
        self._report = ExecutionReport(batch_id=batch_id)
        self._in_flight = 0
        self._elapsed: list[float] = []
        self._upstream: list[float] = []
        self._dispatch: list[float] = []
        self._gate: list[float] = []

    @property
    def report(self) -> ExecutionReport:
        return self._report

    def counters(self) -> dict[str, float]:
        """Cumulative totals, for the telemetry sampler to difference into rates.

        Read from another thread, so it touches only plain ints -- each is
        updated by a single statement on the loop thread, which cannot tear.
        """
        return {
            "requests": self._report.items_attempted,
            "input_tokens": self._report.input_tokens,
            "output_tokens": self._report.billed_output_tokens,
            "in_flight": self._in_flight,
        }

    def stop(self) -> None:
        """Ask workers to finish the request in hand and then stop."""
        self._stop.set()

    async def run(self, items: Iterable[WorkItem]) -> ExecutionReport:
        work = list(items)
        self._report.items_total = len(work)

        pending = self._filter_completed(work)
        self._report.items_skipped = len(work) - len(pending)

        queue: asyncio.Queue[_Envelope] = asyncio.Queue()
        for item in pending:
            queue.put_nowait(
                _Envelope(item=item, enqueued_at=perf_counter(), enqueued_wall=_utc_now())
            )

        started = perf_counter()
        deadline_task = (
            asyncio.create_task(self._enforce_deadline(), name="deadline")
            if self._deadline_s
            else None
        )
        if self._telemetry is not None:
            await self._telemetry.start()

        workers = [
            asyncio.create_task(self._worker(queue), name=f"worker-{n}")
            for n in range(self._workers)
        ]
        outcomes: list[Any] = []
        try:
            # return_exceptions so every worker is settled before cleanup runs.
            # The default would propagate the first failure while its siblings
            # were still mid-request, and the ledger would then be closed out
            # from under them -- turning one provider bug into a handful of
            # lost records and an unraisable exception per orphan task.
            outcomes = await asyncio.gather(*workers, return_exceptions=True)
        except asyncio.CancelledError:
            # Ctrl-C, or an outer timeout. Stop taking new work, but let the
            # ledger finish writing what has already been paid for.
            self._stop.set()
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            self._report.stopped_early = True
            raise
        finally:
            if deadline_task is not None:
                deadline_task.cancel()
            if self._telemetry is not None:
                await self._telemetry.stop()
                self._report.telemetry = self._telemetry.summary()
            self._report.duration_s = perf_counter() - started
            self._report.latency = LatencySummary.of(
                self._elapsed, self._upstream, self._dispatch, self._gate
            )
            self._report.regulator = _regulator_stats(self._regulator)
            # Everything issued must be on disk before the report is believed --
            # and before write volume is read, since the counters only advance
            # as batches reach the file. Reading them first reports whatever
            # happened to have flushed, which on a fast run is nothing.
            await self._ledger.drain()
            self._report.ledger = _ledger_stats(self._ledger)

        # Surface a worker failure only after every sibling has settled and
        # the records they produced are safely written.
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(
                outcome, asyncio.CancelledError
            ):
                raise outcome

        if self._stop.is_set():
            self._report.stopped_early = True
        return self._report

    # -- internals -------------------------------------------------------

    def _filter_completed(self, work: Sequence[WorkItem]) -> list[WorkItem]:
        if not self._resume:
            return list(work)
        done = completed_item_ids(self._run_dir)
        if not done:
            return list(work)
        return [item for item in work if item.item_id not in done]

    async def _enforce_deadline(self) -> None:
        assert self._deadline_s is not None
        await asyncio.sleep(self._deadline_s)
        self._stop.set()

    async def _worker(self, queue: asyncio.Queue[_Envelope]) -> None:
        while not self._stop.is_set():
            try:
                envelope = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await self._process(envelope)

    async def _process(self, envelope: _Envelope) -> None:
        item = envelope.item
        # Time spent queued: the signal that says add workers, as opposed to
        # gate delay, which says raise the budget.
        dispatch_delay_ms = (perf_counter() - envelope.enqueued_at) * 1000.0
        profile = self._profile_for(item.profile)

        # Projection left to the regulator so its rolling p95 is used rather
        # than the configured default, which measurement showed is dominated
        # by reasoning and therefore not well predicted by the answer length.
        permit = await self._regulator.reserve(item.profile)
        result: GenerationResult | None = None
        self._in_flight += 1
        try:
            result = await self._provider.generate(
                item.question,
                system_prompt=item.system_prompt,
                profile=profile,
            )
        finally:
            self._in_flight -= 1
            # In a finally so a cancellation cannot leak the concurrency slot
            # and shrink the pool for the rest of the run.
            self._regulator.settle(
                permit, result.usage.billed_output_tokens if result else 0
            )

        if result.disposition is Disposition.THROTTLED:
            # Reported explicitly: retries inside the provider have already
            # absorbed the individual 429s, so nothing observable reaches the
            # regulator by the time the request resolves.
            self._regulator.on_throttle()

        await self._record(item, result, envelope, dispatch_delay_ms, permit.gate_delay_ms)

    async def _record(
        self,
        item: WorkItem,
        result: GenerationResult,
        envelope: _Envelope,
        dispatch_delay_ms: float,
        gate_delay_ms: float,
    ) -> None:
        write_started = perf_counter()
        await self._ledger.record(
            item,
            result,
            batch_id=self._batch_id,
            enqueued_at=envelope.enqueued_wall,
            dispatch_delay_ms=dispatch_delay_ms,
            gate_delay_ms=gate_delay_ms,
        )
        # Normally a queue put and therefore ~0. It becomes visible only under
        # backpressure, which is precisely when knowing is worth something.
        record_ms = (perf_counter() - write_started) * 1000.0

        report = self._report
        report.items_attempted += 1
        report.dispositions[result.disposition.value] += 1
        report.input_tokens += result.usage.input_tokens
        report.billed_output_tokens += result.usage.billed_output_tokens
        report.cached_input_tokens += result.usage.cached_input_tokens
        if result.attempts > 1:
            report.retried += 1

        self._elapsed.append(result.elapsed_ms)
        self._upstream.append(result.upstream_ms)
        self._dispatch.append(dispatch_delay_ms)
        self._gate.append(gate_delay_ms)

        breakdown = report.time_breakdown
        breakdown.waiting_upstream_ms += result.upstream_ms
        breakdown.queued_for_worker_ms += dispatch_delay_ms
        breakdown.gated_by_budget_ms += gate_delay_ms
        breakdown.decoding_ms += result.decode_ms
        breakdown.writing_ms += record_ms
        breakdown.other_overhead_ms += max(
            0.0, result.elapsed_ms - result.upstream_ms - result.decode_ms
        )

        if self._progress and report.items_attempted % self._progress_every == 0:
            await self._emit_progress()

    async def _emit_progress(self) -> None:
        if self._progress is None:
            return
        snapshot = ExecutionProgress(
            attempted=self._report.items_attempted,
            total=self._report.items_total - self._report.items_skipped,
            dispositions=Counter(self._report.dispositions),
        )
        outcome = self._progress(snapshot)
        if asyncio.iscoroutine(outcome):
            await outcome


def _ledger_stats(ledger: RunLedger) -> dict[str, Any]:
    """Per-stream write volume, plus the totals worth comparing across runs."""
    stats: dict[str, Any] = {"persisting": ledger.persisting}
    total_bytes = 0
    for name, stream in ledger.stats.items():
        if stream is None:
            stats[name] = None
            continue
        stats[name] = {
            "records": stream.written,
            "bytes": stream.bytes_written,
            "batches": stream.batches,
        }
        total_bytes += stream.bytes_written
    stats["total_bytes"] = total_bytes
    return stats


def _regulator_stats(regulator: FlowRegulator) -> dict[str, Any]:
    stats = getattr(regulator, "stats", None)
    if stats is None:
        return {}
    return {
        "issued": stats.issued,
        "settled": stats.settled,
        "throttle_signals": stats.throttle_signals,
        "projected_tokens": stats.projected_tokens,
        "actual_tokens": stats.actual_tokens,
        "projection_error": round(stats.projection_error, 4),
        "mean_gate_delay_ms": round(stats.mean_gate_delay_ms, 3),
        "max_gate_delay_ms": round(stats.max_gate_delay_ms, 3),
    }


__all__ = [
    "ExecutionProgress",
    "ExecutionReport",
    "Executor",
    "LatencySummary",
]
