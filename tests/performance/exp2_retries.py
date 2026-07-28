"""Experiment 2: Production Retry Behavior

Repeats selected parallelism levels with retries enabled to measure how
production retry behavior affects reliability and latency.
"""
from pathlib import Path

from llm import Gemini, RetryingLLM
from tests.performance.parallelism_harness import build_arg_parser, run_cli

RESULTS_DIR = Path(__file__).parent / "results" / "exp2_retries"

_DEFAULT_PARALLELISM_LEVELS = "200,400,800"


def main() -> None:
    parser = build_arg_parser()
    parser.description = __doc__
    parser.set_defaults(parallelism_levels=_DEFAULT_PARALLELISM_LEVELS)
    run_cli(
        parser, RESULTS_DIR, llm_factory=lambda p: RetryingLLM(Gemini(parallelism=p)), retries_enabled=True,
    )


if __name__ == "__main__":
    main()
