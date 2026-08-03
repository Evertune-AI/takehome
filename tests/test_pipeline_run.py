"""The production driver.

Tests the parts that can be exercised without spending quota: parsing a work
list, the dry-run estimate, and CLI overrides. Actually issuing a batch is
covered by the executor tests against a fake provider, and by running it.
"""

from __future__ import annotations

import json

import pytest

from engine.work import WorkItem
from pipeline_run import _overrides, estimate, load_work_items, parse_args


def write_jsonl(tmp_path, rows) -> str:
    path = tmp_path / "work.jsonl"
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return str(path)


class TestWorkList:
    def test_reads_the_shipped_sample(self):
        items = load_work_items("workloads/geo_sample.jsonl")
        assert len(items) == 16
        assert all(isinstance(i, WorkItem) for i in items)
        first = items[0]
        assert first.item_id == "rank-0001"
        assert first.category == "running shoes"
        assert "Nike" in first.brands_asked
        assert first.profile == "brand_ranking"

    def test_limit_truncates(self, tmp_path):
        path = write_jsonl(tmp_path, [{"item_id": str(i), "question": "q"} for i in range(10)])
        assert len(load_work_items(path, limit=3)) == 3

    def test_unknown_fields_are_carried_through(self, tmp_path):
        # A corpus should be able to bring its own dimensions without the
        # driver knowing about them; they land in the record for analysis.
        path = write_jsonl(tmp_path, [
            {"item_id": "a", "question": "q", "market": "UK", "wave": 3}
        ])
        item = load_work_items(path)[0]
        assert item.extra == {"market": "UK", "wave": 3}
        assert item.context()["market"] == "UK"

    def test_blank_lines_and_comments_are_skipped(self, tmp_path):
        path = tmp_path / "work.jsonl"
        path.write_text(
            '# a comment\n\n{"item_id":"a","question":"q"}\n\n', encoding="utf-8"
        )
        assert len(load_work_items(path)) == 1

    def test_missing_required_fields_name_the_line(self, tmp_path):
        path = write_jsonl(tmp_path, [{"item_id": "a"}])
        with pytest.raises(ValueError, match=r"work.jsonl:1: missing \['question'\]"):
            load_work_items(path)

    def test_malformed_json_names_the_line(self, tmp_path):
        path = tmp_path / "work.jsonl"
        path.write_text('{"item_id":"a","question":"q"}\n{not json\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"work.jsonl:2: not valid JSON"):
            load_work_items(path)

    def test_duplicate_ids_are_rejected(self, tmp_path):
        # Resume keys on item_id, so duplicates make it ambiguous which record
        # stands for which request.
        path = write_jsonl(tmp_path, [
            {"item_id": "a", "question": "q1"},
            {"item_id": "a", "question": "q2"},
        ])
        with pytest.raises(ValueError, match="duplicate item_id"):
            load_work_items(path)


class TestEstimate:
    def test_counts_only_pending_work(self):
        items = load_work_items("workloads/geo_sample.jsonl")
        plan = estimate(items, skipped=10)
        assert plan["pending"] == 6
        assert plan["billed_output_tokens"] == 6 * 867

    def test_nothing_pending_costs_nothing(self):
        items = load_work_items("workloads/geo_sample.jsonl")
        plan = estimate(items, skipped=len(items))
        assert plan["pending"] == 0
        assert plan["usd"] == 0.0

    def test_cost_scales_with_output_not_input(self):
        # Output length drives cost; the 30-token prompts are noise beside it.
        items = load_work_items("workloads/geo_sample.jsonl")
        plan = estimate(items, skipped=0)
        input_share = plan["input_tokens"] / 1e6 * 0.30
        assert input_share < plan["usd"] * 0.05


class TestCli:
    def test_dry_run_is_the_default(self):
        args = parse_args(["--work", "w.jsonl"])
        assert args.confirm is False

    def test_concurrency_sets_both_pool_and_regulator(self):
        # Setting only one would either cap the run below its configured
        # concurrency or let the regulator admit more than the pool can carry.
        args = parse_args(["--work", "w.jsonl", "--concurrency", "64"])
        overrides = _overrides(args)
        assert overrides["provider"]["max_concurrent"] == 64
        assert overrides["regulator"]["max_concurrent"] == 64

    def test_overrides_are_absent_when_not_given(self):
        assert _overrides(parse_args(["--work", "w.jsonl"])) == {}

    def test_resume_can_be_disabled(self):
        args = parse_args(["--work", "w.jsonl", "--no-resume"])
        assert _overrides(args)["resume"] is False

    def test_work_is_required(self):
        with pytest.raises(SystemExit):
            parse_args([])
