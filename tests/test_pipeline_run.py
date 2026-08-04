"""The production driver.

Tests the parts that can be exercised without spending quota: the dry-run
estimate and CLI overrides. Workload parsing is covered in test_workload.py;
issuing a batch is covered by the executor tests against a fake provider, and
by running it.
"""

from __future__ import annotations

import pytest

from config.workload import Workload
from pipeline_run import _overrides, estimate, parse_args


def write_jsonl(tmp_path, rows) -> str:
    path = tmp_path / "work.jsonl"
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return str(path)


class TestEstimate:
    def test_counts_only_pending_work(self):
        items = Workload.load("workloads/geo_sample.json", env={}).items
        plan = estimate(items, skipped=10)
        assert plan["pending"] == 6
        assert plan["billed_output_tokens"] == 6 * 867

    def test_nothing_pending_costs_nothing(self):
        items = Workload.load("workloads/geo_sample.json", env={}).items
        plan = estimate(items, skipped=len(items))
        assert plan["pending"] == 0
        assert plan["usd"] == 0.0

    def test_cost_scales_with_output_not_input(self):
        # Output length drives cost; the 30-token prompts are noise beside it.
        items = Workload.load("workloads/geo_sample.json", env={}).items
        plan = estimate(items, skipped=0)
        input_share = plan["input_tokens"] / 1e6 * 0.30
        assert input_share < plan["usd"] * 0.05


class TestCli:
    def test_dry_run_is_the_default(self):
        args = parse_args(["--work", "w.json"])
        assert args.confirm is False

    def test_concurrency_sets_both_pool_and_regulator(self):
        # Setting only one would either cap the run below its configured
        # concurrency or let the regulator admit more than the pool can carry.
        args = parse_args(["--work", "w.json", "--concurrency", "64"])
        overrides = _overrides(args)
        assert overrides["provider"]["max_concurrent"] == 64
        assert overrides["regulator"]["max_concurrent"] == 64

    def test_overrides_are_absent_when_not_given(self):
        assert _overrides(parse_args(["--work", "w.json"])) == {}

    def test_resume_can_be_disabled(self):
        args = parse_args(["--work", "w.json", "--no-resume"])
        assert _overrides(args)["resume"] is False

    def test_work_is_required(self):
        with pytest.raises(SystemExit):
            parse_args([])
