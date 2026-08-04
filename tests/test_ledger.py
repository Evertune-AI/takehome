"""The result ledger.

Two properties carry most of the weight: every request produces a record
whether or not it succeeded, and an interrupted run remains readable and
resumable. The second is what a torn final line tests -- that is what a
process killed mid-write actually leaves behind.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from engine.ledger import (
    RETRYABLE_DISPOSITIONS,
    SCHEMA_VERSION,
    Ledger,
    LedgerClosed,
    RunLedger,
    build_observation,
    build_response,
    completed_item_ids,
    join_run,
    ledger_paths,
    read_records,
    read_responses,
    read_run,
)
from engine.work import WorkItem
from llm.dispositions import Disposition
from llm.result import GenerationResult, TokenUsage


def item(item_id: str = "item-000001", **kwargs) -> WorkItem:
    kwargs.setdefault("question", "top 5 running shoe brands?")
    kwargs.setdefault("profile", "brand_ranking")
    return WorkItem(item_id=item_id, **kwargs)


def result(disposition: Disposition = Disposition.COMPLETE, **kwargs) -> GenerationResult:
    kwargs.setdefault("answer", "1. Brand A")
    kwargs.setdefault(
        "usage", TokenUsage(input_tokens=30, visible_output_tokens=168, hidden_output_tokens=699)
    )
    return GenerationResult(disposition=disposition, **kwargs)


class TestRecordShape:
    def test_carries_identity_context_and_outcome(self):
        record = build_observation(
            item("item-000123", category="running shoes", audience="marathon runners",
                 brands_asked=["Brand A"], template_id="top5-v3"),
            result(),
            batch_id="2026-08-03T00:00:00Z-a3f9",
            lane_id=2,
            gate_delay_ms=340.0,
        )

        assert record["schema_version"] == SCHEMA_VERSION
        assert record["item_id"] == "item-000123"
        assert record["lane_id"] == 2
        assert record["category"] == "running shoes"
        assert record["template_id"] == "top5-v3"
        assert record["disposition"] == "complete"
        assert record["gate_delay_ms"] == 340.0

    def test_token_counts_stay_split(self):
        record = build_observation(item(), result(), batch_id="b", lane_id=0)
        assert record["visible_output_tokens"] == 168
        assert record["hidden_output_tokens"] == 699
        assert record["billed_output_tokens"] == 867
        # Derived at analysis time against a versioned price table, never
        # frozen at write time.
        assert "cost_usd" not in record

    def test_failures_are_recorded_with_partial_data(self):
        record = build_observation(
            item(),
            result(
                Disposition.THROTTLED,
                answer=None,
                fault_type="ThrottleFault",
                http_status=429,
                usage=TokenUsage(),
            ),
            batch_id="b",
            lane_id=0,
        )
        assert record["disposition"] == "throttled"
        assert record["fault_type"] == "ThrottleFault"
        # The text lives in the other stream; a failure has none anyway.
        assert "answer" not in record
        assert record["answer_chars"] == 0

    def test_extra_fields_pass_through(self):
        record = build_observation(
            item(extra={"experiment": "thinking_off"}), result(), batch_id="b", lane_id=0
        )
        assert record["experiment"] == "thinking_off"


class TestWriting:
    async def test_records_round_trip(self, tmp_path):
        path = tmp_path / "observations-0.jsonl"
        async with Ledger(path) as ledger:
            for i in range(5):
                await ledger.write(
                    build_observation(item(f"item-{i}"), result(), batch_id="b", lane_id=0)
                )

        records = list(read_records(path))
        assert [r["item_id"] for r in records] == [f"item-{i}" for i in range(5)]
        assert all(r["disposition"] == "complete" for r in records)

    async def test_appends_rather_than_truncating(self, tmp_path):
        # A resumed run must not destroy the records that told it what to skip.
        path = tmp_path / "observations-0.jsonl"
        async with Ledger(path) as ledger:
            await ledger.write(build_observation(item("first"), result(), batch_id="b", lane_id=0))
        async with Ledger(path) as ledger:
            await ledger.write(build_observation(item("second"), result(), batch_id="b", lane_id=0))

        assert [r["item_id"] for r in read_records(path)] == ["first", "second"]

    async def test_batches_many_writes(self, tmp_path):
        path = tmp_path / "observations-0.jsonl"
        async with Ledger(path, batch_max=64) as ledger:
            for i in range(200):
                await ledger.write(
                    build_observation(item(f"item-{i}"), result(), batch_id="b", lane_id=0)
                )
            await ledger.drain()
            assert ledger.stats.written == 200
            # Coalesced: one thread hop per batch, not per record.
            assert ledger.stats.batches < 200

        assert sum(1 for _ in read_records(path)) == 200

    async def test_stats_track_dispositions(self, tmp_path):
        path = tmp_path / "observations-0.jsonl"
        async with Ledger(path) as ledger:
            await ledger.write(build_observation(item("a"), result(), batch_id="b", lane_id=0))
            await ledger.write(
                build_observation(item("b"), result(Disposition.CLIPPED), batch_id="b", lane_id=0)
            )
            await ledger.drain()
            assert ledger.stats.dispositions["complete"] == 1
            assert ledger.stats.dispositions["clipped"] == 1
            assert ledger.stats.pending == 0

    async def test_writing_while_closed_is_an_error(self, tmp_path):
        ledger = Ledger(tmp_path / "observations-0.jsonl")
        with pytest.raises(LedgerClosed):
            await ledger.write({"item_id": "x"})

    async def test_concurrent_writers_do_not_interleave_lines(self, tmp_path):
        # One file per worker means no cross-process contention, but many
        # coroutines inside one worker still share the queue.
        path = tmp_path / "observations-0.jsonl"
        async with Ledger(path) as ledger:
            await asyncio.gather(
                *(
                    ledger.write(
                        build_observation(item(f"item-{i}"), result(), batch_id="b", lane_id=0)
                    )
                    for i in range(100)
                )
            )
            await ledger.drain()

        records = list(read_records(path))
        assert len(records) == 100
        assert {r["item_id"] for r in records} == {f"item-{i}" for i in range(100)}


class TestCrashTolerance:
    def test_torn_final_line_costs_one_record_not_the_file(self, tmp_path):
        # What a process killed mid-write actually leaves behind. Raising here
        # would make an interrupted run unresumable -- precisely when resume
        # is wanted.
        path = tmp_path / "observations-0.jsonl"
        good = json.dumps({"item_id": "a", "disposition": "complete"})
        path.write_text(f"{good}\n{good}\n" + '{"item_id": "c", "dispo', encoding="utf-8")

        corrupt: list[int] = []
        records = list(read_records(path, on_corrupt=corrupt))

        assert len(records) == 2
        assert corrupt == [3]  # reported, not silent

    def test_blank_lines_are_ignored(self, tmp_path):
        path = tmp_path / "observations-0.jsonl"
        good = json.dumps({"item_id": "a", "disposition": "complete"})
        path.write_text(f"{good}\n\n\n{good}\n", encoding="utf-8")
        assert len(list(read_records(path))) == 2

    def test_missing_file_reads_as_empty(self, tmp_path):
        assert list(read_records(tmp_path / "nope.jsonl")) == []


class TestResume:
    def _write(self, tmp_path, lane: int, rows: list[tuple[str, str]]) -> None:
        lines = [
            json.dumps({"item_id": item_id, "disposition": disposition})
            for item_id, disposition in rows
        ]
        (tmp_path / f"observations-{lane}.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def test_completed_items_are_skipped(self, tmp_path):
        self._write(tmp_path, 0, [("a", "complete"), ("b", "complete")])
        assert completed_item_ids(tmp_path) == {"a", "b"}

    def test_transient_failures_are_retried(self, tmp_path):
        self._write(
            tmp_path,
            0,
            [("a", "complete"), ("b", "throttled"), ("c", "upstream_fault"), ("d", "link_fault")],
        )
        # Only 'a' is done; the rest could succeed on a reissue.
        assert completed_item_ids(tmp_path) == {"a"}

    def test_deterministic_failures_are_not_reissued(self, tmp_path):
        # Reissuing a prompt block buys an identical answer and a second bill.
        self._write(tmp_path, 0, [("a", "prompt_blocked"), ("b", "malformed_request")])
        assert completed_item_ids(tmp_path) == {"a", "b"}

    def test_clipped_is_retried_because_it_is_usually_a_config_fault(self, tmp_path):
        self._write(tmp_path, 0, [("a", "clipped")])
        assert Disposition.CLIPPED in RETRYABLE_DISPOSITIONS
        assert completed_item_ids(tmp_path) == set()

    def test_last_record_for_an_item_wins(self, tmp_path):
        # Retried within an earlier run: the outcome that stands is the last.
        self._write(tmp_path, 0, [("a", "throttled"), ("a", "complete")])
        assert completed_item_ids(tmp_path) == {"a"}

    def test_merges_every_lane(self, tmp_path):
        self._write(tmp_path, 0, [("a", "complete")])
        self._write(tmp_path, 1, [("b", "complete")])
        self._write(tmp_path, 2, [("c", "throttled")])

        assert len(ledger_paths(tmp_path)) == 3
        assert completed_item_ids(tmp_path) == {"a", "b"}
        assert len(list(read_run(tmp_path))) == 3

    def test_retryable_set_is_configurable(self, tmp_path):
        self._write(tmp_path, 0, [("a", "throttled")])
        # A caller who wants a strict "never reissue anything" resume.
        assert completed_item_ids(tmp_path, retryable=()) == {"a"}


class TestSplitStreams:
    """Observations and responses are separate files.

    Split because they are read for different reasons and differ greatly in
    size: answer text was 51% of total bytes on 165-token answers, and the
    share rises with output length. A load test that never looks at the text
    was paying roughly double the write bandwidth for it.
    """

    async def test_two_files_are_produced(self, tmp_path):
        async with RunLedger(tmp_path) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert (tmp_path / "observations-0.jsonl").exists()
        assert (tmp_path / "responses-0.jsonl").exists()

    async def test_answer_text_is_only_in_the_response_stream(self, tmp_path):
        async with RunLedger(tmp_path) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        observation = next(iter(read_run(tmp_path)))
        response = next(iter(read_responses(tmp_path)))

        assert "answer" not in observation
        assert response["answer"] == "1. Brand A"
        # Length survives in the observation: it is how clipping shows up in
        # aggregate, and one integer is cheaper than reading the other file.
        assert observation["answer_chars"] == len("1. Brand A")

    async def test_response_stream_carries_disposition_for_filtering(self, tmp_path):
        # So mention counting can exclude truncated answers without a join.
        async with RunLedger(tmp_path) as ledger:
            await ledger.record(item("a"), result(Disposition.CLIPPED), batch_id="b")

        assert next(iter(read_responses(tmp_path)))["disposition"] == "clipped"

    async def test_observations_keep_the_grouping_dimensions(self, tmp_path):
        # "Which template is slowest" is a question about the observation file,
        # so domain context stays there rather than moving with the text.
        async with RunLedger(tmp_path) as ledger:
            await ledger.record(
                item("a", template_id="top5-v1", category="running shoes"),
                result(),
                batch_id="b",
            )

        observation = next(iter(read_run(tmp_path)))
        assert observation["template_id"] == "top5-v1"
        assert observation["category"] == "running shoes"

    async def test_responses_can_be_disabled(self, tmp_path):
        async with RunLedger(tmp_path, responses=False) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert (tmp_path / "observations-0.jsonl").exists()
        assert not (tmp_path / "responses-0.jsonl").exists()
        assert len(list(read_run(tmp_path))) == 1

    async def test_observations_can_be_disabled(self, tmp_path):
        async with RunLedger(tmp_path, observations=False) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert not (tmp_path / "observations-0.jsonl").exists()
        assert len(list(read_responses(tmp_path))) == 1

    async def test_both_can_be_disabled(self, tmp_path):
        # Worth doing once, to confirm the ledger was never the bottleneck.
        ledger = RunLedger(tmp_path, observations=False, responses=False)
        async with ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert ledger.persisting is False
        assert list(tmp_path.iterdir()) == []

    async def test_lane_id_names_both_files(self, tmp_path):
        async with RunLedger(tmp_path, lane_id=3) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert (tmp_path / "observations-3.jsonl").exists()
        assert (tmp_path / "responses-3.jsonl").exists()
        assert next(iter(read_run(tmp_path)))["lane_id"] == 3

    async def test_streams_rejoin_on_batch_and_item(self, tmp_path):
        async with RunLedger(tmp_path) as ledger:
            for i in range(5):
                await ledger.record(item(f"item-{i}"), result(), batch_id="b")

        joined = list(join_run(tmp_path))
        assert len(joined) == 5
        assert all(j["answer"] == "1. Brand A" for j in joined)
        assert all("elapsed_ms" in j for j in joined)

    async def test_join_survives_a_missing_response_stream(self, tmp_path):
        async with RunLedger(tmp_path, responses=False) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        joined = list(join_run(tmp_path))
        assert len(joined) == 1
        assert joined[0]["answer"] is None

    async def test_resume_reads_observations_not_responses(self, tmp_path):
        # Resume must keep working when responses are switched off.
        async with RunLedger(tmp_path, responses=False) as ledger:
            await ledger.record(item("a"), result(), batch_id="b")

        assert completed_item_ids(tmp_path) == {"a"}

    async def test_disabled_streams_still_drain_and_close(self, tmp_path):
        ledger = RunLedger(tmp_path, observations=False, responses=False)
        await ledger.open()
        await ledger.record(item("a"), result(), batch_id="b")
        await ledger.drain()
        await ledger.close()  # must not raise
