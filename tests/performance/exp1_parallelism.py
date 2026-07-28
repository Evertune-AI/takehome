"""Experiment 1: Parallelism Sweep (Retries OFF)

Measures latency, throughput, and failures across increasing parallelism
with retries disabled. Responses are retained for later stability analysis.
"""
from pathlib import Path

from llm import Gemini
from tests.performance.parallelism_harness import build_arg_parser, run_cli

RESULTS_DIR = Path(__file__).parent / "results" / "exp1_parallelism"


def main() -> None:
    run_cli(
        build_arg_parser(), RESULTS_DIR, llm_factory=lambda p: Gemini(parallelism=p), retries_enabled=False,
    )


if __name__ == "__main__":
    main()
