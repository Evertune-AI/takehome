"""Host telemetry.

The behaviour worth testing is not that a counter increments -- it is that a
run which was constrained *locally* says so. A capacity number taken while the
event loop was saturated describes this process, not Vertex, and nothing else
in the system can tell the difference.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from engine.telemetry import (
    HAVE_PSUTIL,
    HostTelemetry,
    TelemetrySummary,
    descriptor_limit,
)


class TestSampling:
    async def test_samples_on_an_interval(self):
        async with HostTelemetry(interval_s=0.01) as telemetry:
            await asyncio.sleep(0.12)

        assert len(telemetry.samples) >= 5
        assert telemetry.summary().samples == len(telemetry.samples)

    async def test_records_active_task_count(self):
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        try:
            held = [asyncio.create_task(asyncio.sleep(5)) for _ in range(12)]
            sample = telemetry.sample_now()
            assert sample.active_tasks >= 12
        finally:
            for task in held:
                task.cancel()
            await telemetry.stop()

    async def test_stopping_is_idempotent(self):
        telemetry = HostTelemetry(interval_s=0.01)
        await telemetry.start()
        await telemetry.stop()
        await telemetry.stop()  # must not raise

    async def test_summary_without_samples_is_safe(self):
        telemetry = HostTelemetry(interval_s=10.0)
        summary = telemetry.summary()
        assert isinstance(summary, TelemetrySummary)
        assert summary.samples == 0

    def test_rejects_a_nonsense_interval(self):
        with pytest.raises(ValueError):
            HostTelemetry(interval_s=0)


class TestLoopLag:
    async def test_blocking_the_loop_shows_up_as_lag(self):
        """The signal that says the ceiling is ours.

        A synchronous sleep is exactly what a busy event loop looks like from
        the sampler's point of view: the interval it asked to wait for
        overruns, and the overshoot is delay a request would also have taken.
        """
        telemetry = HostTelemetry(interval_s=0.02, loop_lag_warn_ms=50.0)
        async with telemetry:
            # Yield first, so the sampler is actually mid-interval when the
            # loop seizes up. Blocking before it starts delays nothing, which
            # is the whole point: only work in flight can be held up.
            await asyncio.sleep(0.005)
            time.sleep(0.25)  # deliberately blocking, not awaited
            await asyncio.sleep(0.05)

        summary = telemetry.summary()
        assert summary.loop_lag_ms_max > 50.0
        assert any("event loop lag" in w for w in summary.warnings)

    async def test_an_idle_loop_reports_no_lag_warning(self):
        telemetry = HostTelemetry(interval_s=0.01, loop_lag_warn_ms=250.0)
        async with telemetry:
            await asyncio.sleep(0.1)

        assert not any("event loop lag" in w for w in telemetry.summary().warnings)

    async def test_lag_statistics_are_ordered(self):
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        for lag in (10.0, 20.0, 30.0, 400.0):
            telemetry.sample_now(lag)
        await telemetry.stop()

        summary = telemetry.summary()
        assert summary.loop_lag_ms_mean <= summary.loop_lag_ms_p95 <= summary.loop_lag_ms_max
        assert summary.loop_lag_ms_max == 400.0


class TestProcessMetrics:
    @pytest.mark.skipif(not HAVE_PSUTIL, reason="psutil not installed")
    async def test_captures_cpu_memory_and_descriptors(self):
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        sample = telemetry.sample_now()
        await telemetry.stop()

        assert sample.rss_bytes and sample.rss_bytes > 0
        assert sample.cpu_percent is not None
        assert sample.open_descriptors is not None and sample.open_descriptors > 0

    @pytest.mark.skipif(HAVE_PSUTIL, reason="psutil is installed")
    async def test_absent_psutil_is_reported_not_silently_zero(self):
        # Reporting zeros would read as "healthy" and hide the fact that a
        # local resource ceiling could not have been detected at all.
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        telemetry.sample_now()
        await telemetry.stop()

        assert any("psutil not installed" in w for w in telemetry.summary().warnings)

    def test_descriptor_limit_is_absent_rather_than_invented_on_windows(self):
        limit = descriptor_limit()
        # None where the concept does not apply; a positive number where it does.
        assert limit is None or limit > 0


class TestDescriptorWarning:
    async def test_warns_when_descriptors_approach_the_limit(self, monkeypatch):
        # Exhaustion presents as connection failures indistinguishable from
        # vendor rejection, so the warning has to arrive while there is still
        # time to interpret them.
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        sample = telemetry.sample_now()
        sample.open_descriptors = 900
        telemetry._descriptor_limit = 1000
        await telemetry.stop()

        assert any("descriptors peaked" in w for w in telemetry.summary().warnings)

    async def test_no_warning_with_headroom(self):
        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        sample = telemetry.sample_now()
        sample.open_descriptors = 100
        telemetry._descriptor_limit = 10_000
        await telemetry.stop()

        assert not any("descriptors peaked" in w for w in telemetry.summary().warnings)


class TestSerialisation:
    async def test_summary_is_json_ready_for_the_descriptor(self):
        import json

        async with HostTelemetry(interval_s=0.01) as telemetry:
            await asyncio.sleep(0.05)

        blob = json.dumps(telemetry.summary().as_record())
        assert "loop_lag_ms_max" in blob

    async def test_samples_are_json_ready_for_correlation(self):
        import json

        telemetry = HostTelemetry(interval_s=10.0)
        await telemetry.start()
        record = telemetry.sample_now(12.5).as_record()
        await telemetry.stop()

        assert json.loads(json.dumps(record))["loop_lag_ms"] == 12.5

    async def test_samples_can_be_discarded_for_a_long_soak(self):
        # A multi-hour run at 2s intervals accumulates thousands of samples;
        # the summary is what matters, and keeping every one is optional.
        async with HostTelemetry(interval_s=0.01, keep_samples=False) as telemetry:
            await asyncio.sleep(0.05)

        assert telemetry.samples == []
