import importlib.util
import asyncio
import io
import json
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "load_test.py"
SPEC = importlib.util.spec_from_file_location("load_test", MODULE_PATH)
load_test = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(load_test)


def test_parse_concurrency_accepts_a_ramp():
    assert load_test.parse_concurrency("1, 5,10") == [1, 5, 10]


def test_percentile_handles_empty_and_known_values():
    assert load_test.percentile([], 0.95) is None
    assert load_test.percentile([10, 20, 30, 40, 50], 0.95) == 50


def test_filename_slug_makes_test_names_safe_for_paths():
    assert load_test.filename_slug("LT-02: Trail Running Baseline!") == "lt-02-trail-running-baseline"


def test_parser_accepts_provider_and_custom_prompts():
    args = load_test.build_parser().parse_args(
        [
            "--provider",
            "together",
            "--test-name",
            "baseline trail running",
            "--system-prompt",
            "Be brief.",
            "--user-prompt",
            "Summarize this text.",
        ]
    )

    assert args.provider == "together"
    assert args.test_name == "baseline trail running"
    assert args.system_prompt == "Be brief."
    assert args.user_prompt == "Summarize this text."
    assert args.request_timeout_seconds == 30.0


def test_suite_case_arguments_loads_a_relative_prompt_file(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Analyze outdoor brand visibility.")
    manifest_path = tmp_path / "suite.json"
    manifest_path.write_text(
        json.dumps(
            {
                "name": "Pilot Suite",
                "cases": [
                    {
                        "test_name": "packet",
                        "concurrency": [1, 5],
                        "duration_seconds": 30,
                        "user_prompt_file": "prompt.txt",
                    }
                ],
            }
        )
    )
    base_args = load_test.build_parser().parse_args(["--suite", str(manifest_path)])
    suite = load_test.load_suite(manifest_path)
    case_args = load_test.suite_case_arguments(base_args, suite["cases"][0], manifest_path)

    assert suite["name"] == "pilot-suite"
    assert case_args.concurrency == [1, 5]
    assert case_args.user_prompt == "Analyze outdoor brand visibility."


def test_write_raw_result_writes_one_json_record():
    output = io.StringIO()
    load_test.write_raw_result(
        output,
        load_test.RawRequestResult(
            stage_concurrency=10,
            request_number=3,
            completed_at="2026-07-17T00:00:00+00:00",
            latency_ms=123.45,
            answer="A synthetic answer",
            input_tokens=12,
            output_tokens=8,
            error_type=None,
        ),
    )

    assert json.loads(output.getvalue()) == {
        "stage_concurrency": 10,
        "request_number": 3,
        "completed_at": "2026-07-17T00:00:00+00:00",
        "latency_ms": 123.45,
        "answer": "A synthetic answer",
        "input_tokens": 12,
        "output_tokens": 8,
        "error_type": None,
        "workload_name": "default",
        "candidate_tokens": None,
        "thinking_tokens": None,
        "finish_reason": None,
    }


def test_load_workload_mix_resolves_prompt_files_and_selects_by_weight(tmp_path):
    (tmp_path / "packet.txt").write_text("Synthetic packet")
    mix_path = tmp_path / "mix.json"
    mix_path.write_text(
        json.dumps(
            {
                "workloads": [
                    {
                        "name": "short",
                        "weight": 2,
                        "system_prompt": "system-a",
                        "user_prompt": "user-a",
                    },
                    {
                        "name": "packet",
                        "weight": 1,
                        "system_prompt": "system-b",
                        "user_prompt_file": "packet.txt",
                    },
                ]
            }
        )
    )

    workloads = load_test.load_workload_mix(mix_path)

    assert workloads[1].user_prompt == "Synthetic packet"
    assert [load_test.choose_workload(workloads, number).name for number in range(1, 7)] == [
        "short",
        "packet",
        "short",
        "short",
        "packet",
        "short",
    ]


async def test_run_stage_reports_each_workload_separately():
    class ImmediateProvider:
        async def ask_generic_question(self, *_args):
            return load_test.LLM.SimpleResponse("ok", 1, 1)

    workloads = [
        load_test.Workload("short", 1, "system", "short"),
        load_test.Workload("complex", 1, "system", "complex"),
    ]
    metrics = await load_test.run_stage(
        ImmediateProvider(),
        concurrency=1,
        duration_seconds=0.001,
        system_prompt="unused",
        user_prompt="unused",
        temperature=0.0,
        request_timeout_seconds=1,
        raw_results=io.StringIO(),
        workloads=workloads,
    )

    assert set(metrics.workloads) == {"short", "complex"}
    assert sum(item["attempted"] for item in metrics.workloads.values()) == metrics.attempted


async def test_run_stage_records_request_timeouts_as_failures():
    class SlowProvider:
        async def ask_generic_question(self, *_args):
            await asyncio.sleep(0.02)

    raw_results = io.StringIO()
    metrics = await load_test.run_stage(
        SlowProvider(),
        concurrency=1,
        duration_seconds=0.01,
        system_prompt="system",
        user_prompt="user",
        temperature=0.0,
        request_timeout_seconds=0.001,
        raw_results=raw_results,
    )

    assert metrics.failed > 0
    assert metrics.errors == {"TimeoutError": metrics.failed}
    assert all(
        json.loads(line)["error_type"] == "TimeoutError"
        for line in raw_results.getvalue().splitlines()
    )


async def test_warm_up_records_timeouts_without_raising():
    class SlowProvider:
        async def ask_generic_question(self, *_args):
            await asyncio.sleep(0.02)

    metrics = await load_test.warm_up(
        SlowProvider(),
        count=2,
        system_prompt="system",
        user_prompt="user",
        temperature=0.0,
        request_timeout_seconds=0.001,
    )

    assert metrics.attempted == 2
    assert metrics.succeeded == 0
    assert metrics.failed == 2
    assert metrics.errors == {"TimeoutError": 2}
