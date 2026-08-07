""" Runs load tests

Sample usage:
python -m tests.load_tests.run --concurrency=50,100,500 --per_stage_duration_s=100 --llm_client=mock --report_csv_path=./mock_50_500.csv --response_samples_path=./mock_responses
"""

import argparse
import asyncio

from tests.load_tests.runner import Runner
from tests.load_tests.stage import Stage
from tests.load_tests.report import report_stages, write_responses
from tests.fixtures.mock_llm import MockLLM
from llm.gemini import Gemini
from tests.testdata.prompts import MOCK_PROMPTS

_LLM_CLIENTS = {
    "mock": lambda _: MockLLM(),
    "gemini": lambda args: Gemini(model_id=args.model_id, grounded=args.grounded),
}


async def main(args: argparse.Namespace) -> None:

    runner = Runner(
        llm_client=_LLM_CLIENTS[args.llm_client](args),
        prompts=MOCK_PROMPTS,
        temperature=args.temperature,
    )

    stages: list[Stage] = []
    per_stage_duration_s = args.per_stage_duration_s
    for concurrent_requests in [
        int(concurrency) for concurrency in args.concurrency.split(",")
    ]:
        stage = await runner.run_stage(
            concurrent_requests=concurrent_requests,
            per_stage_duration_s=per_stage_duration_s,
        )
        stages.append(stage)

        if stage.error_rate > args.max_error_rate:
            print("Hit max error rate, stopping")
            break

    report_stages(csv_path=args.report_csv_path, stages=stages)
    if args.response_samples_path:
        write_responses(
            path=args.response_samples_path,
            stages=stages,
            n_samples_per_stage=args.samples_per_stage,
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM provider load harness")
    parser.add_argument(
        "--concurrency", required=True, help="List of concurrency levels to test"
    )
    parser.add_argument(
        "--per_stage_duration_s",
        type=int,
        required=True,
        help="How many seconds to run each stage",
    )
    parser.add_argument(
        "--llm_client",
        choices=sorted(_LLM_CLIENTS),
        required=True,
        help="LLM client implementation",
    )
    parser.add_argument(
        "--grounded", action="store_true", help="Enable search if the model supports it"
    )
    parser.add_argument("--model_id", required=True, help="Model id to use")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature to use for the request",
    )
    parser.add_argument(
        "--max_error_rate",
        type=float,
        default=0.01,
        help="Max error rate per stage before stopping the test",
    )
    parser.add_argument("--report_csv_path", type=str, required=True)
    parser.add_argument(
        "--response_samples_path",
        type=str,
        help="If provided, will write a sample of responses as jsonl",
    )
    parser.add_argument(
        "--samples_per_stage",
        type=int,
        default=100,
        help="How many elements to sample per stage",
    )
    return parser.parse_args()


if __name__ == "__main__":
    _args = _parse_args()
    asyncio.run(main(_args))
