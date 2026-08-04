"""Host telemetry: is the ceiling theirs, or ours?

This answers the one question a capacity number is worthless without. When
throughput stops rising, the cause is either the vendor refusing more work or
this process running out of something -- CPU, memory, descriptors, event-loop
headroom -- and **the two look identical from outside**. Local descriptor
exhaustion in particular presents as a storm of connection failures
indistinguishable from vendor-side rejection unless the count was being watched.

**Sampling runs on a thread, not on the event loop.** An earlier coroutine
version was starved by the exact condition it existed to measure: a saturated
loop cannot schedule the sampler either, so a degraded run produced *fewer*
samples than a healthy one -- 1 against 8 over the same window. A thread is
scheduled by the OS, so it keeps sampling while the loop is jammed, and its
writes never touch the request path.

Loop lag is still measured, from outside, without blocking. The sampler posts a
callback through ``call_soon_threadsafe`` and notes when it fires; if a probe is
still pending at the next tick, *its age is the lag*. A stuck loop therefore
reports a growing number rather than no number.

Each sample also carries the run's live counters, so requests/sec and tokens/sec
share a timestamp with CPU and disk IO. That is what makes one file plottable
without joining anything.
"""

from __future__ import annotations

import asyncio
import csv
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any, Callable, Mapping

try:  # pragma: no cover - presence is environment-dependent
    import psutil

    _PROCESS: Any = psutil.Process(os.getpid())
    _PROCESS.cpu_percent(interval=None)  # prime; the first call always returns 0
    HAVE_PSUTIL = True
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]
    _PROCESS = None
    HAVE_PSUTIL = False


#: Loop lag above this means our own process is delaying request servicing.
LOOP_LAG_WARN_MS = 250.0

#: Warn when descriptors reach this share of the limit, while there is still
#: time to interpret the failures that follow.
DESCRIPTOR_WARN_RATIO = 0.8

TELEMETRY_FILENAME = "telemetry.csv"

#: Column order for the CSV. Fixed so a plotting script can rely on it.
SAMPLE_FIELDS = (
    "t_s",
    "loop_lag_ms",
    "active_tasks",
    "cpu_percent",
    "rss_mb",
    "open_descriptors",
    "disk_read_kb_s",
    "disk_write_kb_s",
    "requests_done",
    "requests_per_s",
    "input_tokens_per_s",
    "output_tokens_per_s",
    "in_flight",
)

#: Counters the executor exposes for rate calculation.
CounterSource = Callable[[], Mapping[str, float]]


@dataclass(slots=True)
class Sample:
    """One observation, with host metrics and run rates on a shared clock."""

    t_s: float = 0.0
    loop_lag_ms: float = 0.0
    active_tasks: int = 0
    cpu_percent: float | None = None
    rss_mb: float | None = None
    open_descriptors: int | None = None
    disk_read_kb_s: float | None = None
    disk_write_kb_s: float | None = None
    requests_done: int = 0
    requests_per_s: float = 0.0
    input_tokens_per_s: float = 0.0
    output_tokens_per_s: float = 0.0
    in_flight: int = 0

    def as_record(self) -> dict[str, Any]:
        return asdict(self)

    def as_row(self) -> list[Any]:
        return [getattr(self, name) for name in SAMPLE_FIELDS]


@dataclass(slots=True)
class TelemetrySummary:
    """Peaks and averages, for the run report."""

    samples: int = 0
    duration_s: float = 0.0
    have_process_metrics: bool = HAVE_PSUTIL
    sampled_off_thread: bool = True
    loop_lag_ms_mean: float = 0.0
    loop_lag_ms_p95: float = 0.0
    loop_lag_ms_max: float = 0.0
    active_tasks_max: int = 0
    in_flight_max: int = 0
    cpu_percent_mean: float | None = None
    cpu_percent_max: float | None = None
    rss_mb_max: float | None = None
    open_descriptors_max: int | None = None
    descriptor_limit: int | None = None
    disk_write_kb_s_max: float | None = None
    requests_per_s_max: float = 0.0
    output_tokens_per_s_max: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


def descriptor_limit() -> int | None:
    """Soft descriptor limit, or ``None`` where the concept does not apply.

    Windows has no ``RLIMIT_NOFILE`` equivalent for sockets, so this reports
    nothing rather than inventing a number.
    """
    try:
        import resource
    except ImportError:
        return None
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return None if soft == resource.RLIM_INFINITY else soft


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


class HostTelemetry:
    """Samples this process on a wall-clock interval, from its own thread.

    ``counters`` returns the run's cumulative totals -- requests completed,
    tokens in and out, requests in flight. Rates are differenced between ticks
    so they land on the same timestamps as CPU and disk, which is what lets one
    file be plotted without a join.

    ``sink_path`` writes a CSV as sampling proceeds. The writes happen on the
    sampler thread, so persistence costs the request path nothing.
    """

    def __init__(
        self,
        *,
        interval_s: float = 1.0,
        counters: CounterSource | None = None,
        sink_path: str | os.PathLike[str] | None = None,
        keep_samples: bool = True,
        loop_lag_warn_ms: float = LOOP_LAG_WARN_MS,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.interval_s = interval_s
        self.counters = counters
        self.sink_path = Path(sink_path) if sink_path else None
        self.keep_samples = keep_samples
        self.loop_lag_warn_ms = loop_lag_warn_ms

        self.samples: list[Sample] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._descriptor_limit = descriptor_limit()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._probe_sent_at: float | None = None
        self._probe_lag_ms = 0.0

        self._prev: dict[str, float] = {}
        self._prev_at: float | None = None
        self._prev_io: tuple[int, int] | None = None

        self._sink: Any = None
        self._writer: Any = None

    # -- lifecycle -------------------------------------------------------

    async def __aenter__(self) -> "HostTelemetry":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._thread is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._started_at = perf_counter()
        self._stopped_at = None
        self._stop.clear()
        self._open_sink()
        self._thread = threading.Thread(
            target=self._run, name="telemetry", daemon=True
        )
        self._thread.start()

    async def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        # Joining off the loop, so a sampler mid-write cannot stall the loop.
        await asyncio.to_thread(self._thread.join, 5.0)
        self._thread = None
        self._stopped_at = perf_counter()
        self._close_sink()

    def _open_sink(self) -> None:
        if self.sink_path is None:
            return
        self.sink_path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.sink_path.exists() or self.sink_path.stat().st_size == 0
        self._sink = open(self.sink_path, "a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._sink)
        if fresh:
            self._writer.writerow(SAMPLE_FIELDS)

    def _close_sink(self) -> None:
        if self._sink is not None:
            self._sink.flush()
            self._sink.close()
            self._sink = None
            self._writer = None

    # -- sampling --------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            started = perf_counter()
            try:
                self.record(self.collect())
            except Exception:  # pragma: no cover - never kill the sampler
                pass
            # Sleep the remainder, so samples land on a wall-clock cadence
            # rather than drifting by however long collection took.
            self._stop.wait(max(0.0, self.interval_s - (perf_counter() - started)))

    def collect(self) -> Sample:
        """Take one observation. Safe to call from any thread."""
        now = perf_counter()
        sample = Sample(
            t_s=round(now - (self._started_at or now), 3),
            loop_lag_ms=round(self._probe(now), 3),
            active_tasks=self._task_count(),
        )

        if _PROCESS is not None:
            try:
                sample.cpu_percent = _PROCESS.cpu_percent(interval=None)
                sample.rss_mb = round(_PROCESS.memory_info().rss / 1e6, 2)
                sample.open_descriptors = _open_descriptors()
                self._fill_disk_io(sample, now)
            except Exception:  # pragma: no cover - process may be gone
                pass

        self._fill_rates(sample, now)
        return sample

    def record(self, sample: Sample) -> None:
        if self.keep_samples:
            self.samples.append(sample)
        if self._writer is not None:
            self._writer.writerow(sample.as_row())
            # Flush per sample: at one row a second this costs nothing, and a
            # run killed mid-flight keeps its series up to the last tick --
            # which is exactly the run whose telemetry gets studied.
            self._sink.flush()

    def _probe(self, now: float) -> float:
        """Loop lag, measured from outside without blocking.

        A pending probe means the loop has not run our callback yet, so its
        age *is* the current lag. A stuck loop therefore reports a growing
        number rather than reporting nothing.
        """
        if self._loop is None:
            return 0.0
        if self._probe_sent_at is not None:
            return (now - self._probe_sent_at) * 1000.0

        self._probe_sent_at = now
        try:
            self._loop.call_soon_threadsafe(self._probe_fired)
        except RuntimeError:  # pragma: no cover - loop already closed
            self._probe_sent_at = None
        return self._probe_lag_ms

    def _probe_fired(self) -> None:
        if self._probe_sent_at is not None:
            self._probe_lag_ms = (perf_counter() - self._probe_sent_at) * 1000.0
        self._probe_sent_at = None

    def _task_count(self) -> int:
        if self._loop is None:
            return 0
        try:
            return len(asyncio.all_tasks(self._loop))
        except RuntimeError:  # pragma: no cover
            return 0

    def _fill_disk_io(self, sample: Sample, now: float) -> None:
        counters = getattr(_PROCESS, "io_counters", None)
        if counters is None:
            return
        io = counters()
        current = (io.read_bytes, io.write_bytes)
        if self._prev_io is not None and self._prev_at is not None:
            span = now - self._prev_at
            if span > 0:
                sample.disk_read_kb_s = round(
                    (current[0] - self._prev_io[0]) / span / 1024, 2
                )
                sample.disk_write_kb_s = round(
                    (current[1] - self._prev_io[1]) / span / 1024, 2
                )
        self._prev_io = current

    def _fill_rates(self, sample: Sample, now: float) -> None:
        if self.counters is None:
            self._prev_at = now
            return
        try:
            current = dict(self.counters())
        except Exception:  # pragma: no cover
            self._prev_at = now
            return

        sample.requests_done = int(current.get("requests", 0))
        sample.in_flight = int(current.get("in_flight", 0))

        if self._prev and self._prev_at is not None:
            span = now - self._prev_at
            if span > 0:
                def rate(key: str) -> float:
                    return round(
                        (current.get(key, 0) - self._prev.get(key, 0)) / span, 3
                    )

                sample.requests_per_s = rate("requests")
                sample.input_tokens_per_s = rate("input_tokens")
                sample.output_tokens_per_s = rate("output_tokens")

        self._prev = current
        self._prev_at = now

    # -- reporting -------------------------------------------------------

    def summary(self) -> TelemetrySummary:
        duration = (self._stopped_at or perf_counter()) - (self._started_at or 0.0)
        summary = TelemetrySummary(
            samples=len(self.samples),
            duration_s=round(max(0.0, duration), 3),
            descriptor_limit=self._descriptor_limit,
        )
        if not self.samples:
            if not HAVE_PSUTIL:
                summary.warnings.append(_NO_PSUTIL)
            return summary

        def column(name: str) -> list[float]:
            return [
                getattr(s, name)
                for s in self.samples
                if getattr(s, name) is not None
            ]

        lags = column("loop_lag_ms")
        summary.loop_lag_ms_mean = round(fmean(lags), 3)
        summary.loop_lag_ms_p95 = round(percentile(lags, 0.95), 3)
        summary.loop_lag_ms_max = round(max(lags), 3)
        summary.active_tasks_max = max(column("active_tasks") or [0])
        summary.in_flight_max = max(column("in_flight") or [0])
        summary.requests_per_s_max = max(column("requests_per_s") or [0.0])
        summary.output_tokens_per_s_max = max(column("output_tokens_per_s") or [0.0])

        cpu = column("cpu_percent")
        if cpu:
            summary.cpu_percent_mean = round(fmean(cpu), 2)
            summary.cpu_percent_max = max(cpu)
        rss = column("rss_mb")
        if rss:
            summary.rss_mb_max = max(rss)
        fds = column("open_descriptors")
        if fds:
            summary.open_descriptors_max = int(max(fds))
        writes = column("disk_write_kb_s")
        if writes:
            summary.disk_write_kb_s_max = max(writes)

        summary.warnings = self._warnings(summary)
        return summary

    def _warnings(self, summary: TelemetrySummary) -> list[str]:
        warnings: list[str] = []
        if not HAVE_PSUTIL:
            warnings.append(_NO_PSUTIL)

        if summary.loop_lag_ms_max > self.loop_lag_warn_ms:
            warnings.append(
                f"event loop lag peaked at {summary.loop_lag_ms_max:.0f}ms "
                f"(threshold {self.loop_lag_warn_ms:.0f}ms): this process was "
                f"the constraint for part of the run, so latency measured here "
                f"includes our own scheduling delay and is not purely the "
                f"vendor's"
            )

        if (
            summary.open_descriptors_max is not None
            and summary.descriptor_limit
            and summary.open_descriptors_max
            > summary.descriptor_limit * DESCRIPTOR_WARN_RATIO
        ):
            warnings.append(
                f"descriptors peaked at {summary.open_descriptors_max} of a "
                f"{summary.descriptor_limit} limit: exhaustion presents as "
                f"connection failures that look exactly like vendor rejection"
            )

        expected = summary.duration_s / self.interval_s
        if expected >= 4 and summary.samples < expected * 0.6:
            # Should no longer happen now sampling is off-thread. If it does,
            # the machine itself is starved and every number here is suspect.
            warnings.append(
                f"only {summary.samples} samples in {summary.duration_s:.0f}s "
                f"at a {self.interval_s}s interval: the sampler thread was "
                f"itself starved, so peaks may be understated"
            )
        return warnings


_NO_PSUTIL = (
    "psutil not installed: CPU, memory, descriptor and disk counts "
    "unavailable, so a local resource ceiling cannot be distinguished from a "
    "vendor one"
)


def _open_descriptors() -> int | None:
    """Open handles, by whichever name the platform uses."""
    if _PROCESS is None:
        return None
    for attribute in ("num_fds", "num_handles"):
        counter = getattr(_PROCESS, attribute, None)
        if counter is not None:
            try:
                return int(counter())
            except Exception:  # pragma: no cover
                return None
    return None


def read_telemetry(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read a telemetry CSV back, with numbers as numbers.

    Blank cells stay ``None`` rather than becoming zero -- "not measured" and
    "measured as nothing" are different claims, and only one of them means the
    host was idle.
    """
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if value is None or value == "":
                    row[key] = None
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


__all__ = [
    "DESCRIPTOR_WARN_RATIO",
    "HAVE_PSUTIL",
    "LOOP_LAG_WARN_MS",
    "SAMPLE_FIELDS",
    "TELEMETRY_FILENAME",
    "HostTelemetry",
    "Sample",
    "TelemetrySummary",
    "descriptor_limit",
    "percentile",
    "read_telemetry",
]
