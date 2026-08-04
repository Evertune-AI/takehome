"""The analysis command.

Every number in a write-up should be regenerable from committed raw data by
one command, so what matters here is that the command reads what the pipeline
writes and computes the same figures from it -- not that it prints prettily.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from analyze import (  # noqa: E402
    group_by,
    load_run,
    report_quiet,
    summarise,
    telemetry_summary,
)


def observation(**kwargs):
    base = {
        "disposition": "complete",
        "elapsed_ms": 5000.0,
        "upstream_ms": 4900.0,
        "dispatch_delay_ms": 50.0,
        "gate_delay_ms": 10.0,
        "attempts": 1,
        "input_tokens": 30,
        "cached_input_tokens": 0,
        "visible_output_tokens": 168,
        "hidden_output_tokens": 699,
        "billed_output_tokens": 867,
        "template_id": "top5-v1",
    }
    base.update(kwargs)
    return base


class TestSummarise:
    def test_empty_is_not_an_error(self):
        assert summarise([])["requests"] == 0

    def test_counts_and_rates(self):
        rows = (
            [observation() for _ in range(8)]
            + [observation(disposition="clipped")]
            + [observation(disposition="throttled")]
        )
        summary = summarise(rows)

        assert summary["requests"] == 10
        assert summary["completion_rate"] == 0.8
        assert summary["clipped_rate"] == 0.1
        assert summary["throttled_rate"] == 0.1

    def test_latency_percentiles_are_ordered(self):
        rows = [observation(elapsed_ms=float(ms)) for ms in range(100, 1100, 100)]
        latency = summarise(rows)["latency_ms"]
        assert latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]

    def test_reasoning_share_is_computed_from_the_split_counts(self):
        # The figure that makes naive "output tokens" accounting wrong.
        tokens = summarise([observation()])["tokens"]
        assert tokens["reasoning_share"] == pytest.approx(699 / 867, abs=1e-3)
        assert tokens["billed_output_total"] == 867

    def test_token_spread_is_reported_not_just_the_mean(self):
        # Output varies nearly fourfold on near-identical prompts, so a mean
        # alone hides the thing that matters for projection.
        rows = [observation(billed_output_tokens=n) for n in (282, 700, 1069)]
        tokens = summarise(rows)["tokens"]
        assert tokens["billed_output_min"] == 282
        assert tokens["billed_output_max"] == 1069

    def test_retries_are_counted(self):
        rows = [observation(), observation(attempts=3)]
        assert summarise(rows)["retried"] == 1

    def test_missing_fields_do_not_crash(self):
        assert summarise([{"disposition": "void"}])["requests"] == 1


class TestGrouping:
    def test_splits_by_any_field(self):
        rows = [
            observation(template_id="a", elapsed_ms=1000.0),
            observation(template_id="a", elapsed_ms=3000.0),
            observation(template_id="b", elapsed_ms=9000.0, billed_output_tokens=2000),
        ]
        grouped = group_by(rows, "template_id")

        assert set(grouped) == {"a", "b"}
        assert grouped["a"]["requests"] == 2
        assert grouped["b"]["mean_billed_tokens"] == 2000
        assert grouped["b"]["p50_ms"] > grouped["a"]["p50_ms"]

    def test_completion_rate_is_per_group(self):
        rows = [
            observation(category="x"),
            observation(category="x", disposition="clipped"),
            observation(category="y"),
        ]
        grouped = group_by(rows, "category")
        assert grouped["x"]["completion_rate"] == 0.5
        assert grouped["y"]["completion_rate"] == 1.0


class TestTelemetrySummary:
    def test_empty_is_not_an_error(self):
        assert telemetry_summary([]) == {}

    def test_peaks_are_taken_across_samples(self):
        samples = [
            {"t_s": 0.0, "loop_lag_ms": 1.0, "cpu_percent": 10.0, "requests_per_s": 2.0},
            {"t_s": 1.0, "loop_lag_ms": 9.0, "cpu_percent": 40.0, "requests_per_s": 6.0},
        ]
        summary = telemetry_summary(samples)
        assert summary["loop_lag_ms_max"] == 9.0
        assert summary["cpu_percent_max"] == 40.0
        assert summary["requests_per_s_max"] == 6.0
        assert summary["span_s"] == 1.0

    def test_absent_columns_stay_none_rather_than_zero(self):
        # "not measured" and "measured as nothing" are different claims.
        summary = telemetry_summary([{"t_s": 0.0, "loop_lag_ms": 1.0}])
        assert summary["cpu_percent_max"] is None


class TestAgainstCommittedRun:
    """Reads the real run committed to the repository."""

    run_dir = Path("results/geo_sample")

    @pytest.mark.skipif(not run_dir.exists(), reason="no committed run")
    def test_loads_all_three_artefacts(self):
        data = load_run(self.run_dir)
        assert len(data["observations"]) == 16
        assert data["telemetry"], "telemetry series missing"
        assert data["descriptor"]["batch_id"]

    @pytest.mark.skipif(not run_dir.exists(), reason="no committed run")
    def test_report_is_json_serialisable(self):
        payload = report_quiet(load_run(self.run_dir), dimension="template_id")
        blob = json.loads(json.dumps(payload))

        assert blob["summary"]["requests"] == 16
        assert blob["grouped_by"] == "template_id"
        assert blob["time_breakdown"]["shares"]["waiting_upstream_ms"] > 0

    @pytest.mark.skipif(not run_dir.exists(), reason="no committed run")
    def test_reasoning_dominates_billed_output(self):
        # Holds across every measurement so far: ~76-81% of billed output is
        # reasoning, not answer.
        summary = summarise(load_run(self.run_dir)["observations"])
        assert summary["tokens"]["reasoning_share"] > 0.6


class TestMissingData:
    def test_a_run_with_persistence_off_reports_nothing_rather_than_crashing(
        self, tmp_path
    ):
        (tmp_path / "run.json").write_text("{}", encoding="utf-8")
        data = load_run(tmp_path)
        assert data["observations"] == []
        assert report_quiet(data, dimension=None)["summary"]["requests"] == 0
