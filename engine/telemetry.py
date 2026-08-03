"""Host telemetry: is the ceiling theirs, or ours?

This exists to answer one question, and it is the question a capacity number is
worthless without. When throughput stops rising, the cause is either the vendor
refusing more work or this process running out of something -- CPU, memory,
descriptors, event-loop headroom -- and **the two look identical from the
outside**. Local descriptor exhaustion in particular presents as a storm of
connection failures that is indistinguishable from vendor-side rejection unless
you were watching the descriptor count at the time.

The most informative signal here needs no dependency at all. **Event-loop lag**
is measured by sleeping for a known interval and seeing how much longer it
actually took: if the loop is saturated, a 2-second sleep returns late, and the
overshoot is time our own code spent hogging the loop rather than servicing
requests. For an asyncio client that is the earliest and clearest sign that we,
not the vendor, are the constraint.

``psutil`` adds CPU, memory and descriptor counts. It is optional: without it
the sampler still runs and still reports lag, and says so rather than
reporting zeros that would read as "healthy".

**Known limitation: the sampler is starved by the condition it measures.** A
saturated loop cannot schedule the sampler either, so a badly degraded run
produces *fewer* samples than a healthy one -- measured at 1 sample versus 8
over the same wall-clock window. Peaks therefore survive but duty cycle does
not: a summary saying lag hit 250ms cannot also say what fraction of the run
was spent there, and averages across samples are biased toward the healthy
periods when sampling actually happened. Read ``loop_lag_ms_max`` and the
sample count together; a low count over a long run is itself a symptom. Fixing
this properly needs an out-of-process monitor, which is not worth it here.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, dataclass, field
from statistics import fmean
from time import perf_counter
from typing import Any

try:  # pragma: no cover - presence is environment-dependent
    import psutil

    _PROCESS: Any = psutil.Process(os.getpid())
    # First call establishes the baseline and always returns 0.0; get it out
    # of the way here so the first real sample is meaningful.
    _PROCESS.cpu_percent(interval=None)
    HAVE_PSUTIL = True
except Exception:  # pragma: no cover - ImportError, or a hardened platform
    psutil = None  # type: ignore[assignment]
    _PROCESS = None
    HAVE_PSUTIL = False


#: Loop lag above this means our own process is delaying request servicing.
#: Chosen well below human-perceptible but well above scheduler noise.
LOOP_LAG_WARN_MS = 250.0

#: Warn when descriptors reach this share of the limit, while there is still
#: time to interpret the failures that follow.
DESCRIPTOR_WARN_RATIO = 0.8


@dataclass(slots=True)
class Sample:
    """One observation of the host."""

    at_s: float
    loop_lag_ms: float
    active_tasks: int
    cpu_percent: float | None = None
    rss_bytes: int | None = None
    open_descriptors: int | None = None

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TelemetrySummary:
    """Peaks and averages, for the run descriptor."""

    samples: int = 0
    duration_s: float = 0.0
    have_process_metrics: bool = HAVE_PSUTIL
    loop_lag_ms_mean: float = 0.0
    loop_lag_ms_p95: float = 0.0
    loop_lag_ms_max: float = 0.0
    active_tasks_max: int = 0
    cpu_percent_mean: float | None = None
    cpu_percent_max: float | None = None
    rss_bytes_max: int | None = None
    open_descriptors_max: int | None = None
    descriptor_limit: int | None = None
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
    """Samples this process on an interval while a run is in flight.

    Use as an async context manager. Sampling is deliberately cheap -- a few
    counter reads -- because a monitor heavy enough to perturb what it measures
    reports its own overhead as the system's behaviour.
    """

    def __init__(
        self,
        *,
        interval_s: float = 2.0,
        keep_samples: bool = True,
        loop_lag_warn_ms: float = LOOP_LAG_WARN_MS,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.interval_s = interval_s
        self.keep_samples = keep_samples
        self.loop_lag_warn_ms = loop_lag_warn_ms
        self.samples: list[Sample] = []
        self._task: asyncio.Task[None] | None = None
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._descriptor_limit = descriptor_limit()

    async def __aenter__(self) -> "HostTelemetry":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._task is not None:
            return
        self._started_at = perf_counter()
        self._stopped_at = None
        self._task = asyncio.create_task(self._run(), name="telemetry")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        self._stopped_at = perf_counter()

    def sample_now(self, loop_lag_ms: float = 0.0) -> Sample:
        """Take one observation. Exposed so tests need no wall-clock wait."""
        sample = Sample(
            at_s=perf_counter() - (self._started_at or perf_counter()),
            loop_lag_ms=loop_lag_ms,
            active_tasks=len(asyncio.all_tasks()),
        )
        if _PROCESS is not None:
            try:
                sample.cpu_percent = _PROCESS.cpu_percent(interval=None)
                sample.rss_bytes = _PROCESS.memory_info().rss
                sample.open_descriptors = _open_descriptors()
            except Exception:  # pragma: no cover - process may be gone
                pass
        if self.keep_samples:
            self.samples.append(sample)
        return sample

    async def _run(self) -> None:
        while True:
            # Sleeping for a known interval and measuring the overshoot is the
            # measurement: whatever the loop was too busy to get back to us
            # for is exactly the delay a request would also have suffered.
            expected = self.interval_s
            started = perf_counter()
            await asyncio.sleep(expected)
            lag_ms = max(0.0, (perf_counter() - started - expected) * 1000.0)
            self.sample_now(lag_ms)

    def summary(self) -> TelemetrySummary:
        duration = (self._stopped_at or perf_counter()) - (self._started_at or 0.0)
        summary = TelemetrySummary(
            samples=len(self.samples),
            duration_s=max(0.0, duration),
            descriptor_limit=self._descriptor_limit,
        )
        if not self.samples:
            if not HAVE_PSUTIL:
                summary.warnings.append(
                    "psutil not installed: CPU, memory and descriptor counts "
                    "unavailable, so a local resource ceiling cannot be "
                    "distinguished from a vendor one"
                )
            return summary

        lags = [s.loop_lag_ms for s in self.samples]
        summary.loop_lag_ms_mean = fmean(lags)
        summary.loop_lag_ms_p95 = percentile(lags, 0.95)
        summary.loop_lag_ms_max = max(lags)
        summary.active_tasks_max = max(s.active_tasks for s in self.samples)

        cpu = [s.cpu_percent for s in self.samples if s.cpu_percent is not None]
        if cpu:
            summary.cpu_percent_mean = fmean(cpu)
            summary.cpu_percent_max = max(cpu)
        rss = [s.rss_bytes for s in self.samples if s.rss_bytes is not None]
        if rss:
            summary.rss_bytes_max = max(rss)
        fds = [
            s.open_descriptors for s in self.samples if s.open_descriptors is not None
        ]
        if fds:
            summary.open_descriptors_max = max(fds)

        summary.warnings = self._warnings(summary)
        return summary

    def _warnings(self, summary: TelemetrySummary) -> list[str]:
        warnings: list[str] = []

        if not HAVE_PSUTIL:
            warnings.append(
                "psutil not installed: CPU, memory and descriptor counts "
                "unavailable, so a local resource ceiling cannot be "
                "distinguished from a vendor one"
            )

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

        return warnings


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


__all__ = [
    "DESCRIPTOR_WARN_RATIO",
    "HAVE_PSUTIL",
    "LOOP_LAG_WARN_MS",
    "HostTelemetry",
    "Sample",
    "TelemetrySummary",
    "descriptor_limit",
    "percentile",
]
