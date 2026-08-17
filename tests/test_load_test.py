import asyncio
import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from google.genai import types
from google.genai.errors import ClientError, ServerError

from llm import GeminiResponseError, LLM
from load_test import async_main, parse_args, percentile, run_load_test


class FakeProvider(LLM):
    def __init__(
        self,
        failures: set[str] | None = None,
        delays: dict[str, float] | None = None,
        errors: dict[str, Exception] | None = None,
    ):
        self.failures = failures or set()
        self.delays = delays or {}
        self.errors = errors or {}
        self.active = 0
        self.maximum_active = 0
        self.questions = []

    def parallelism(self):
        return 2

    async def ask_generic_question(self, system_prompt, question, temperature):
        self.questions.append(question)
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            await asyncio.sleep(self.delays.get(question, 0.001))
            if question in self.errors:
                raise self.errors[question]
            if question in self.failures:
                raise RuntimeError("synthetic failure")
            return LLM.SimpleResponse(answer="ok", input_tokens=3, output_tokens=1)
        finally:
            self.active -= 1


class LoadTestTests(unittest.IsolatedAsyncioTestCase):
    def test_percentile_uses_nearest_rank(self):
        self.assertIsNone(percentile([], 95))
        self.assertEqual(percentile([4, 1, 3, 2], 50), 2)
        self.assertEqual(percentile([4, 1, 3, 2], 95), 4)
        with self.assertRaisesRegex(ValueError, "between 0 and 100"):
            percentile([1], 101)

    async def test_aggregates_successes_failures_and_tokens(self):
        provider = FakeProvider(failures={"bad"})
        report = await run_load_test(
            provider,
            requests=4,
            concurrency=2,
            prompts=("good", "bad"),
        )

        summary = report["summary"]
        self.assertEqual(summary["successful_requests"], 2)
        self.assertEqual(summary["failed_requests"], 2)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["input_tokens"], 6)
        self.assertEqual(summary["output_tokens"], 2)
        self.assertEqual(summary["errors"], {"RuntimeError": 2})
        self.assertGreater(summary["attempted_requests_per_second"], 0)
        self.assertGreater(summary["successful_requests_per_second"], 0)
        self.assertGreater(summary["input_tokens_per_second"], 0)
        self.assertGreater(summary["output_tokens_per_second"], 0)
        self.assertEqual(summary["average_input_tokens_per_success"], 3)
        self.assertEqual(summary["average_output_tokens_per_success"], 1)
        self.assertIsNotNone(summary["latency_seconds"]["successful"]["p95"])
        self.assertIsNotNone(summary["latency_seconds"]["failed"]["p95"])
        self.assertIsNotNone(summary["latency_seconds"]["all_attempts"]["p95"])
        successful_requests = [
            request for request in report["requests"] if request["success"]
        ]
        self.assertTrue(
            all(request["answer_characters"] == 2 for request in successful_requests)
        )
        self.assertTrue(
            all(request["answer"] is None for request in successful_requests)
        )

    async def test_bounds_active_requests_to_concurrency(self):
        provider = FakeProvider()
        await run_load_test(provider, requests=10, concurrency=3, prompts=("ok",))

        self.assertEqual(provider.maximum_active, 3)

    async def test_aggregates_thinking_and_generated_tokens(self):
        class ThinkingProvider(FakeProvider):
            async def ask_generic_question(self, system_prompt, question, temperature):
                return LLM.SimpleResponse(
                    answer="ok",
                    input_tokens=3,
                    output_tokens=4,
                    thinking_tokens=5,
                )

        report = await run_load_test(
            ThinkingProvider(),
            requests=2,
            concurrency=1,
            prompts=("think",),
            warmup_requests=1,
        )

        self.assertEqual(report["warmup"]["thinking_tokens"], 5)
        self.assertEqual(report["warmup"]["generated_tokens"], 9)
        summary = report["summary"]
        self.assertEqual(summary["thinking_tokens"], 10)
        self.assertEqual(summary["generated_tokens"], 18)
        self.assertEqual(summary["average_thinking_tokens_per_success"], 5)
        self.assertEqual(summary["average_generated_tokens_per_success"], 9)
        self.assertGreater(summary["thinking_tokens_per_second"], 0)
        self.assertGreater(summary["generated_tokens_per_second"], 0)
        self.assertEqual(summary["total_experiment_thinking_tokens"], 15)
        self.assertEqual(summary["total_experiment_generated_tokens"], 27)

    async def test_validates_configuration(self):
        provider = FakeProvider()
        invalid_arguments = (
            {"requests": 0, "concurrency": 1},
            {"requests": 1, "concurrency": 0},
            {"requests": 1, "concurrency": 1, "prompts": ()},
            {"requests": 1, "concurrency": 1, "timeout_seconds": 0},
            {"requests": 1, "concurrency": 1, "warmup_requests": -1},
            {"requests": 1, "concurrency": 1, "max_retries": -1},
            {
                "requests": 1,
                "concurrency": 1,
                "retry_base_delay_seconds": -1,
            },
            {
                "requests": 1,
                "concurrency": 1,
                "retry_max_delay_seconds": -1,
            },
        )

        for arguments in invalid_arguments:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                await run_load_test(provider, **arguments)

    async def test_times_out_and_reports_all_failure_metrics(self):
        provider = FakeProvider(delays={"slow": 0.05})

        report = await run_load_test(
            provider,
            requests=2,
            concurrency=2,
            prompts=("slow",),
            timeout_seconds=0.005,
        )

        summary = report["summary"]
        self.assertEqual(summary["successful_requests"], 0)
        self.assertEqual(summary["failed_requests"], 2)
        self.assertEqual(summary["successful_requests_per_second"], 0)
        self.assertIsNone(summary["average_input_tokens_per_success"])
        self.assertIsNone(summary["average_output_tokens_per_success"])
        self.assertIsNone(summary["latency_seconds"]["successful"]["p95"])
        self.assertIsNotNone(summary["latency_seconds"]["failed"]["p95"])
        self.assertEqual(summary["errors"], {"TimeoutError": 2})

    async def test_records_configuration_request_timing_and_warmup(self):
        provider = FakeProvider()

        report = await run_load_test(
            provider,
            requests=2,
            concurrency=5,
            prompts=("first", "second"),
            workload_name="interview_workload",
            temperature=0.4,
            timeout_seconds=12,
            warmup_requests=1,
            project="test-project",
            location="europe-west1",
            model="test-model",
            thinking_budget=0,
            max_output_tokens=256,
            include_answers=True,
        )

        self.assertEqual(provider.questions, ["first", "first", "second"])
        self.assertEqual(report["warmup"]["requested_requests"], 1)
        self.assertEqual(report["warmup"]["completed_requests"], 1)
        self.assertEqual(report["warmup"]["failed_requests"], 0)
        self.assertEqual(report["warmup"]["input_tokens"], 3)
        self.assertEqual(report["warmup"]["output_tokens"], 1)
        self.assertEqual(report["warmup"]["attempts"], 1)
        self.assertEqual(report["warmup"]["retries"], 0)
        self.assertIsNotNone(report["warmup"]["latency_seconds"]["p95"])
        self.assertLessEqual(report["started_at"], report["measured_started_at"])
        self.assertGreaterEqual(
            report["summary"]["total_experiment_duration_seconds"],
            report["summary"]["duration_seconds"],
        )
        self.assertEqual(report["summary"]["input_tokens"], 6)
        self.assertEqual(report["summary"]["output_tokens"], 2)
        self.assertEqual(report["summary"]["total_experiment_input_tokens"], 9)
        self.assertEqual(report["summary"]["total_experiment_output_tokens"], 3)
        self.assertEqual(report["summary"]["attempts"], 2)
        self.assertEqual(report["summary"]["retries"], 0)
        self.assertEqual(
            report["configuration"],
            {
                "requests": 2,
                "concurrency": 5,
                "effective_concurrency": 2,
                "warmup_requests": 1,
                "workload_name": "interview_workload",
                "prompt_count": 2,
                "temperature": 0.4,
                "timeout_seconds": 12,
                "project": "test-project",
                "location": "europe-west1",
                "model": "test-model",
                "thinking_budget": 0,
                "max_output_tokens": 256,
                "include_answers": True,
                "max_retries": 0,
                "retry_base_delay_seconds": 0.5,
                "retry_max_delay_seconds": 8.0,
            },
        )
        self.assertEqual(
            [result["request_id"] for result in report["requests"]],
            [0, 1],
        )
        self.assertEqual([result["prompt_id"] for result in report["requests"]], [0, 1])
        self.assertTrue(
            all(result["started_offset_seconds"] >= 0 for result in report["requests"])
        )
        self.assertEqual(
            [result["answer_characters"] for result in report["requests"]],
            [2, 2],
        )
        self.assertEqual(
            [result["answer"] for result in report["requests"]],
            ["ok", "ok"],
        )

    async def test_warmup_failure_aborts_measured_run(self):
        provider = FakeProvider(failures={"bad"})

        with self.assertRaisesRegex(RuntimeError, "warm-up request 0 failed"):
            await run_load_test(
                provider,
                requests=1,
                concurrency=1,
                prompts=("bad",),
                warmup_requests=1,
            )

        self.assertEqual(provider.questions, ["bad"])

    async def test_preserves_structured_gemini_diagnostics_as_json(self):
        response = type(
            "Response",
            (),
            {
                "candidates": [
                    type(
                        "Candidate",
                        (),
                        {
                            "finish_reason": types.FinishReason.SAFETY,
                            "finish_message": "candidate blocked",
                        },
                    )()
                ],
                "prompt_feedback": type(
                    "PromptFeedback",
                    (),
                    {
                        "block_reason": types.BlockedReason.SAFETY,
                        "block_reason_message": "prompt blocked",
                    },
                )(),
                "usage_metadata": type(
                    "UsageMetadata",
                    (),
                    {
                        "prompt_token_count": 7,
                        "candidates_token_count": 3,
                        "thoughts_token_count": 11,
                    },
                )(),
            },
        )()
        provider = FakeProvider(errors={"blocked": GeminiResponseError(response)})

        report = await run_load_test(
            provider,
            requests=1,
            concurrency=1,
            prompts=("blocked",),
        )

        request = report["requests"][0]
        self.assertEqual(request["candidate_finish_reasons"], ("SAFETY",))
        self.assertEqual(request["candidate_finish_messages"], ("candidate blocked",))
        self.assertEqual(request["prompt_block_reason"], "SAFETY")
        self.assertEqual(request["prompt_block_message"], "prompt blocked")
        self.assertEqual(request["input_tokens"], 7)
        self.assertEqual(request["output_tokens"], 3)
        self.assertEqual(request["thinking_tokens"], 11)
        self.assertEqual(report["summary"]["failed_input_tokens"], 7)
        self.assertEqual(report["summary"]["failed_output_tokens"], 3)
        self.assertEqual(report["summary"]["failed_thinking_tokens"], 11)
        self.assertEqual(report["summary"]["failed_generated_tokens"], 14)
        self.assertEqual(report["summary"]["total_experiment_input_tokens"], 7)
        self.assertEqual(report["summary"]["total_experiment_generated_tokens"], 14)
        json.dumps(report)

    async def test_records_structured_api_error_without_retry_by_default(self):
        error = ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "try again later",
                }
            },
        )
        provider = FakeProvider(errors={"limited": error})

        report = await run_load_test(
            provider,
            requests=1,
            concurrency=1,
            prompts=("limited",),
        )

        request = report["requests"][0]
        self.assertEqual(request["error_code"], 429)
        self.assertEqual(request["error_status"], "RESOURCE_EXHAUSTED")
        self.assertEqual(request["attempts"], 1)
        self.assertEqual(request["retries"], 0)
        self.assertEqual(report["summary"]["error_codes"], {"429": 1})
        self.assertEqual(
            report["summary"]["error_statuses"],
            {"RESOURCE_EXHAUSTED": 1},
        )

    async def test_retries_transient_error_with_exponential_full_jitter(self):
        class FlakyProvider(FakeProvider):
            def __init__(self):
                super().__init__()
                self.remaining_errors = [
                    ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}}),
                    ServerError(503, {"error": {"status": "UNAVAILABLE"}}),
                ]

            async def ask_generic_question(self, system_prompt, question, temperature):
                if self.remaining_errors:
                    raise self.remaining_errors.pop(0)
                return await super().ask_generic_question(
                    system_prompt,
                    question,
                    temperature,
                )

        with patch("load_test.random.uniform", side_effect=[0.25, 0.75]) as jitter:
            report = await run_load_test(
                FlakyProvider(),
                requests=1,
                concurrency=1,
                prompts=("eventual-success",),
                max_retries=2,
                retry_base_delay_seconds=0.5,
                retry_max_delay_seconds=8,
            )

        request = report["requests"][0]
        self.assertTrue(request["success"])
        self.assertEqual(request["attempts"], 3)
        self.assertEqual(request["retries"], 2)
        self.assertEqual(request["retry_delay_seconds"], 1.0)
        self.assertEqual(request["retry_error_codes"], (429, 503))
        self.assertEqual(
            request["retry_error_statuses"],
            ("RESOURCE_EXHAUSTED", "UNAVAILABLE"),
        )
        self.assertEqual(report["summary"]["attempts"], 3)
        self.assertEqual(report["summary"]["retries"], 2)
        self.assertEqual(report["summary"]["requests_with_retries"], 1)
        self.assertEqual(
            report["summary"]["retried_error_codes"],
            {"429": 1, "503": 1},
        )
        self.assertEqual(
            report["summary"]["retried_error_statuses"],
            {"RESOURCE_EXHAUSTED": 1, "UNAVAILABLE": 1},
        )
        self.assertEqual(jitter.call_args_list[0].args, (0, 0.5))
        self.assertEqual(jitter.call_args_list[1].args, (0, 1.0))

    async def test_does_not_retry_non_transient_client_error(self):
        error = ClientError(400, {"error": {"status": "INVALID_ARGUMENT"}})
        provider = FakeProvider(errors={"invalid": error})

        report = await run_load_test(
            provider,
            requests=1,
            concurrency=1,
            prompts=("invalid",),
            max_retries=2,
        )

        request = report["requests"][0]
        self.assertFalse(request["success"])
        self.assertEqual(request["attempts"], 1)
        self.assertEqual(request["retries"], 0)

    async def test_records_final_failure_when_retries_are_exhausted(self):
        error = ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "try again later",
                }
            },
        )
        provider = FakeProvider(errors={"limited": error})

        with patch("load_test.random.uniform", return_value=0):
            report = await run_load_test(
                provider,
                requests=1,
                concurrency=1,
                prompts=("limited",),
                max_retries=2,
            )

        request = report["requests"][0]
        self.assertFalse(request["success"])
        self.assertEqual(request["attempts"], 3)
        self.assertEqual(request["retries"], 2)
        self.assertEqual(request["retry_error_codes"], (429, 429))
        self.assertEqual(
            request["retry_error_statuses"],
            ("RESOURCE_EXHAUSTED", "RESOURCE_EXHAUSTED"),
        )
        self.assertEqual(request["error_code"], 429)
        self.assertEqual(request["error_status"], "RESOURCE_EXHAUSTED")
        self.assertEqual(report["summary"]["attempts"], 3)
        self.assertEqual(report["summary"]["retries"], 2)
        self.assertEqual(report["summary"]["error_codes"], {"429": 1})
        self.assertEqual(report["summary"]["retried_error_codes"], {"429": 2})

    async def test_async_main_wires_configuration_and_writes_report(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "report.json"
            args = Namespace(
                requests=4,
                concurrency=None,
                timeout_seconds=12.0,
                warmup_requests=1,
                workload_name="cli_test",
                temperature=0.3,
                project="test-project",
                location="europe-west1",
                model="test-model",
                thinking_budget=-1,
                max_output_tokens=128,
                include_answers=True,
                max_retries=2,
                retry_base_delay_seconds=0.25,
                retry_max_delay_seconds=4.0,
                output=output,
            )
            report = {"summary": {"successful_requests": 4}}

            with (
                patch("load_test.parse_args", return_value=args),
                patch("load_test.Gemini") as gemini,
                patch(
                    "load_test.run_load_test",
                    new_callable=AsyncMock,
                    return_value=report,
                ) as runner,
                patch("builtins.print") as print_output,
            ):
                gemini.return_value.parallelism.return_value = 5

                await async_main()

            gemini.assert_called_once_with(
                project="test-project",
                location="europe-west1",
                model="test-model",
                thinking_budget=-1,
                max_output_tokens=128,
            )
            runner.assert_awaited_once_with(
                gemini.return_value,
                requests=4,
                concurrency=5,
                workload_name="cli_test",
                temperature=0.3,
                timeout_seconds=12.0,
                warmup_requests=1,
                project="test-project",
                location="europe-west1",
                model="test-model",
                thinking_budget=-1,
                max_output_tokens=128,
                include_answers=True,
                max_retries=2,
                retry_base_delay_seconds=0.25,
                retry_max_delay_seconds=4.0,
            )
            self.assertEqual(json.loads(output.read_text()), report)
            print_output.assert_called_once_with(
                json.dumps(report["summary"], indent=2)
            )

    def test_explicit_zero_concurrency_is_not_replaced_by_default(self):
        with patch(
            "sys.argv",
            [
                "load_test.py",
                "--output",
                "report.json",
                "--concurrency",
                "0",
                "--project",
                "test-project",
                "--location",
                "europe-west1",
                "--model",
                "test-model",
                "--thinking-budget",
                "-1",
                "--max-output-tokens",
                "256",
                "--include-answers",
                "--max-retries",
                "2",
                "--retry-base-delay-seconds",
                "0.25",
                "--retry-max-delay-seconds",
                "4",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.concurrency, 0)
        self.assertEqual(args.project, "test-project")
        self.assertEqual(args.location, "europe-west1")
        self.assertEqual(args.model, "test-model")
        self.assertEqual(args.thinking_budget, -1)
        self.assertEqual(args.max_output_tokens, 256)
        self.assertTrue(args.include_answers)
        self.assertEqual(args.max_retries, 2)
        self.assertEqual(args.retry_base_delay_seconds, 0.25)
        self.assertEqual(args.retry_max_delay_seconds, 4)


if __name__ == "__main__":
    unittest.main()
