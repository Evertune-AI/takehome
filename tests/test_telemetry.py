"""Host telemetry.

The behaviour worth testing is not that a counter increments -- it is that a
run constrained *locally* says so, and keeps saying so while it is constrained.
The previous coroutine sampler failed exactly there: a saturated loop could not
schedule it, so the worst moments of a run were the least observed.
"""

from __future__ import annotations

import asyncio
import csv
import time

import pytest

from engine.telemetry import (
    HAVE_PSUTIL,
    SAMPLE_FIELDS,
    HostTelemetry,
    TelemetrySummary,
    descriptor_limit,
    read_telemetry,
)


class TestSampling:
    async def test_samples_on_a_wall_clock_interval(self):
        async with HostTelemetry(interval_s=0.02) as telemetry:
            await asyncio.sleep(0.25)

        assert len(telemetry.samples) >= 5
        assert telemetry.summary().samples == len(telemetry.samples)

    async def test_sampling_survives_a_blocked_event_loop(self):
        """The regression the thread exists to prevent.

        A synchronous sleep is what a saturated loop looks like from outside.
        The old coroutine sampler produced one sample where a healthy run
        produced eight -- peaks survived but duty cycle did not, and the
        moments worth studying were the ones least observed.
        """
        telemetry = HostTelemetry(interval_s=0.02)
        async with telemetry:
            await asyncio.sleep(0.05)
            time.sleep(0.4)  # blocking, not awaited: the loop cannot run
            await asyncio.sleep(0.05)

        # A thread is scheduled by the OS, so it kept working throughout.
        assert len(telemetry.samples) >= 8

    async def test_stopping_is_idempotent(self):
        telemetry = HostTelemetry(interval_s=0.01)
        await telemetry.start()
        await telemetry.stop()
        await telemetry.stop()  # must not raise

    async def test_summary_without_samples_is_safe(self):
        telemetry = HostTelemetry(interval_s=10.0)
        assert isinstance(telemetry.summary(), TelemetrySummary)
        assert telemetry.summary().samples == 0

    def test_rejects_a_nonsense_interval(self):
        with pytest.raises(ValueError):
            HostTelemetry(interval_s=0)


class TestLoopLag:
    async def test_blocking_the_loop_is_reported_as_lag(self):
        # Measured from outside: a probe still pending at the next tick has an
        # age, and that age is the lag. A stuck loop reports a growing number
        # rather than reporting nothing.
        telemetry = HostTelemetry(interval_s=0.02, loop_lag_warn_ms=50.0)
        async with telemetry:
            await asyncio.sleep(0.05)
            time.sleep(0.4)
            await asyncio.sleep(0.05)

        summary = telemetry.summary()
        assert summary.loop_lag_ms_max > 50.0
        assert any("event loop lag" in w for w in summary.warnings)

    async def test_an_idle_loop_reports_no_lag_warning(self):
        telemetry = HostTelemetry(interval_s=0.02, loop_lag_warn_ms=250.0)
        async with telemetry:
            await asyncio.sleep(0.2)

        assert not any("event loop lag" in w for w in telemetry.summary().warnings)


class TestRates:
    async def test_counters_become_per_second_rates(self):
        state = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "in_flight": 2}

        telemetry = HostTelemetry(interval_s=0.05, counters=lambda: dict(state))
        async with telemetry:
            for _ in range(6):
                await asyncio.sleep(0.05)
                state["requests"] += 10
                state["input_tokens"] += 300
                state["output_tokens"] += 8000

        rates = [s.requests_per_s for s in telemetry.samples if s.requests_per_s > 0]
        assert rates, "no rate samples produced"
        # ~10 requests per 0.05s tick is ~200/s; wide bounds, since the point
        # is that a rate is derived at all, not that the host is precise.
        assert 20 < max(rates) < 2000
        assert any(s.output_tokens_per_s > 0 for s in telemetry.samples)
        assert telemetry.samples[-1].in_flight == 2

    async def test_cumulative_totals_are_recorded_alongside_rates(self):
        state = {"requests": 0}
        telemetry = HostTelemetry(interval_s=0.03, counters=lambda: dict(state))
        async with telemetry:
            for _ in range(4):
                await asyncio.sleep(0.03)
                state["requests"] += 5

        assert max(s.requests_done for s in telemetry.samples) >= 10

    async def test_a_broken_counter_source_does_not_kill_sampling(self):
        def exploding():
            raise RuntimeError("counters unavailable")

        telemetry = HostTelemetry(interval_s=0.02, counters=exploding)
        async with telemetry:
            await asyncio.sleep(0.15)

        assert len(telemetry.samples) >= 3


class TestProcessMetrics:
    @pytest.mark.skipif(not HAVE_PSUTIL, reason="psutil not installed")
    async def test_captures_cpu_memory_descriptors_and_disk(self):
        telemetry = HostTelemetry(interval_s=0.02)
        async with telemetry:
            # Do some real IO so the disk counters have something to report.
            for _ in range(3):
                await asyncio.sleep(0.05)

        latest = telemetry.samples[-1]
        assert latest.rss_mb and latest.rss_mb > 0
        assert latest.cpu_percent is not None
        assert latest.open_descriptors is not None
        # Deltas need two samples, so the first has none.
        assert any(s.disk_write_kb_s is not None for s in telemetry.samples)

    @pytest.mark.skipif(HAVE_PSUTIL, reason="psutil is installed")
    async def test_absent_psutil_is_reported_not_silently_zero(self):
        # Zeros would read as "healthy" and hide that a local resource ceiling
        # could not have been detected at all.
        async with HostTelemetry(interval_s=0.02) as telemetry:
            await asyncio.sleep(0.05)
        assert any("psutil not installed" in w for w in telemetry.summary().warnings)

    def test_descriptor_limit_is_absent_rather_than_invented_on_windows(self):
        limit = descriptor_limit()
        assert limit is None or limit > 0


class TestCsvSink:
    async def test_writes_a_parseable_csv(self, tmp_path):
        path = tmp_path / "telemetry.csv"
        async with HostTelemetry(interval_s=0.02, sink_path=path) as telemetry:
            await asyncio.sleep(0.15)

        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))

        assert rows[0] == list(SAMPLE_FIELDS)   # header first, fixed order
        assert len(rows) - 1 == len(telemetry.samples)

    async def test_round_trips_with_numbers_as_numbers(self, tmp_path):
        path = tmp_path / "telemetry.csv"
        async with HostTelemetry(interval_s=0.02, sink_path=path) as telemetry:
            await asyncio.sleep(0.1)

        rows = read_telemetry(path)
        assert rows
        assert all(isinstance(r["t_s"], float) for r in rows)
        assert all(isinstance(r["loop_lag_ms"], float) for r in rows)

    async def test_unmeasured_cells_stay_none_rather_than_zero(self, tmp_path):
        # "not measured" and "measured as nothing" are different claims, and
        # only one of them means the host was idle.
        path = tmp_path / "telemetry.csv"
        async with HostTelemetry(interval_s=0.02, sink_path=path) as telemetry:
            await asyncio.sleep(0.05)

        first = read_telemetry(path)[0]
        # Disk rates need a previous sample to difference against.
        assert first["disk_write_kb_s"] is None

    async def test_flushes_as_it_goes_so_a_killed_run_keeps_its_series(self, tmp_path):
        path = tmp_path / "telemetry.csv"
        telemetry = HostTelemetry(interval_s=0.02, sink_path=path)
        await telemetry.start()
        await asyncio.sleep(0.15)

        # Readable before stop() has been called.
        assert len(read_telemetry(path)) >= 2
        await telemetry.stop()

    async def test_appends_across_runs(self, tmp_path):
        path = tmp_path / "telemetry.csv"
        for _ in range(2):
            async with HostTelemetry(interval_s=0.02, sink_path=path):
                await asyncio.sleep(0.1)

        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        # One header, not two.
        assert sum(1 for r in rows if r[0] == "t_s") == 1

    def test_reading_a_missing_file_is_empty(self, tmp_path):
        assert read_telemetry(tmp_path / "absent.csv") == []


class TestSummary:
    async def test_serialises_for_the_descriptor(self, tmp_path):
        import json

        async with HostTelemetry(interval_s=0.02) as telemetry:
            await asyncio.sleep(0.1)

        blob = json.loads(json.dumps(telemetry.summary().as_record()))
        assert "loop_lag_ms_max" in blob
        assert blob["sampled_off_thread"] is True

    async def test_samples_can_be_discarded_for_a_long_soak(self, tmp_path):
        # A multi-hour run accumulates thousands of samples; the CSV is the
        # record, and holding every one in memory is optional.
        path = tmp_path / "telemetry.csv"
        async with HostTelemetry(
            interval_s=0.02, sink_path=path, keep_samples=False
        ) as telemetry:
            await asyncio.sleep(0.1)

        assert telemetry.samples == []
        assert len(read_telemetry(path)) >= 2
