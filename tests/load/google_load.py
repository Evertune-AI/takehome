#!/usr/bin/env python3
"""Load testing harness for Gemini on Vertex AI."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

FailureCriteria = Literal["rate_limit", "rate_limit_or_latency"]

# Allow running as `python tests/load/google_load.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from google.genai.errors import ClientError, ServerError

from config import GOOGLE_MODEL
from llm.google import (
    Google,
    GoogleEmptyResponseError,
    GoogleLLMError,
    GooglePromptBlockedError,
    GoogleResponseFilteredError,
)

SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely."
BASELINE_QUESTION = "What's your favorite hobby?"

CONCURRENT_LEVELS = [1, 10, 20, 50, 100, 200, 500, 1000]
PROMPT_TOKEN_TARGETS = [10, 100, 1000, 5000, 10000, 15000, 20000]
RESPONSE_WORD_TARGETS = [1, 10, 100, 1000, 5000, 10000, 15000, 20000]

SEQUENTIAL_REQUESTS = 100
WARMUP_CALLS = 3
COOLDOWN_SECONDS = 20
HEAVY_BURST_COOLDOWN_SECONDS = 60
MELTDOWN_COOLDOWN_SECONDS = 120
TIMEOUT_RATE_THRESHOLD = 0.10
MELTDOWN_SUCCESS_RATE_THRESHOLD = 0.50
REQUEST_TIMEOUT_SECONDS = 300
SUCCESS_RATE_THRESHOLD = 0.95
LATENCY_MULTIPLIER_THRESHOLD = 2.0

RESULTS_DIR = Path("tests/load/results")


@dataclass
class RequestResult:
    success: bool
    latency: float
    input_tokens: int
    output_tokens: int
    error_type: str | None = None
    error_message: str | None = None


@dataclass
class BatchStats:
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    success_rate: float
    wall_clock_seconds: float
    mean_latency: float
    median_latency: float
    p95_latency: float
    p99_latency: float
    min_latency: float
    max_latency: float
    throughput: float
    mean_token_processing_rate: float
    mean_input_tokens: float
    mean_output_tokens: float
    error_buckets: dict[str, int] = field(default_factory=dict)


def classify_error(exc: BaseException) -> str:
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if isinstance(
        exc,
        (
            GooglePromptBlockedError,
            GoogleEmptyResponseError,
            GoogleResponseFilteredError,
            GoogleLLMError,
        ),
    ):
        return "blocked_filtered"
    if isinstance(exc, ClientError):
        if exc.code == 429:
            return "rate_limit"
        message = str(exc).lower()
        if any(token in message for token in ("quota", "resource_exhausted", "rate limit")):
            return "rate_limit"
        return "other"
    if isinstance(exc, ServerError):
        return "other"

    message = str(exc).lower()
    if any(token in message for token in ("429", "quota", "resource_exhausted", "rate limit")):
        return "rate_limit"
    if "timeout" in message or "timed out" in message:
        return "timeout"
    return "other"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def aggregate_results(
    results: list[RequestResult],
    concurrency: int,
    wall_clock_seconds: float,
) -> BatchStats:
    latencies = [result.latency for result in results]
    successful = [result for result in results if result.success]
    failed = len(results) - len(successful)

    error_buckets: dict[str, int] = {}
    for result in results:
        if result.error_type:
            error_buckets[result.error_type] = error_buckets.get(result.error_type, 0) + 1

    token_rates = [
        result.output_tokens / result.latency
        for result in successful
        if result.latency > 0 and result.output_tokens > 0
    ]

    return BatchStats(
        concurrency=concurrency,
        total_requests=len(results),
        successful_requests=len(successful),
        failed_requests=failed,
        success_rate=len(successful) / len(results) if results else 0.0,
        wall_clock_seconds=wall_clock_seconds,
        mean_latency=statistics.mean(latencies) if latencies else 0.0,
        median_latency=statistics.median(latencies) if latencies else 0.0,
        p95_latency=percentile(latencies, 95),
        p99_latency=percentile(latencies, 99),
        min_latency=min(latencies) if latencies else 0.0,
        max_latency=max(latencies) if latencies else 0.0,
        throughput=len(successful) / wall_clock_seconds if wall_clock_seconds > 0 else 0.0,
        mean_token_processing_rate=statistics.mean(token_rates) if token_rates else 0.0,
        mean_input_tokens=(
            statistics.mean(result.input_tokens for result in successful) if successful else 0.0
        ),
        mean_output_tokens=(
            statistics.mean(result.output_tokens for result in successful) if successful else 0.0
        ),
        error_buckets=error_buckets,
    )


async def run_single_request(
    client: Google,
    question: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    temperature: float = 0.0,
) -> RequestResult:
    start = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            client.ask_generic_question(system_prompt, question, temperature),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        latency = time.perf_counter() - start
        return RequestResult(
            success=True,
            latency=latency,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
    except Exception as exc:
        latency = time.perf_counter() - start
        return RequestResult(
            success=False,
            latency=latency,
            input_tokens=0,
            output_tokens=0,
            error_type=classify_error(exc),
            error_message=str(exc),
        )


async def warmup(
    client: Google,
    question: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> None:
    for _ in range(WARMUP_CALLS):
        await run_single_request(client, question, system_prompt=system_prompt)


def cooldown_seconds_for_batch(stats: BatchStats | None = None) -> int:
    if stats is None:
        return COOLDOWN_SECONDS

    timeout_rate = (
        stats.error_buckets.get("timeout", 0) / stats.total_requests
        if stats.total_requests
        else 0.0
    )
    if stats.success_rate < MELTDOWN_SUCCESS_RATE_THRESHOLD:
        return MELTDOWN_COOLDOWN_SECONDS
    if timeout_rate > TIMEOUT_RATE_THRESHOLD:
        return HEAVY_BURST_COOLDOWN_SECONDS
    return COOLDOWN_SECONDS


async def cooldown(stats: BatchStats | None = None) -> None:
    seconds = cooldown_seconds_for_batch(stats)
    reason = ""
    if stats is not None and seconds > COOLDOWN_SECONDS:
        timeout_rate = stats.error_buckets.get("timeout", 0) / stats.total_requests
        if stats.success_rate < MELTDOWN_SUCCESS_RATE_THRESHOLD:
            reason = f" (low success rate: {stats.success_rate:.0%})"
        elif timeout_rate > TIMEOUT_RATE_THRESHOLD:
            reason = f" (high timeout rate: {timeout_rate:.0%})"
    print(f"  Cooling down for {seconds}s{reason}...")
    await asyncio.sleep(seconds)


def is_batch_failure(
    stats: BatchStats,
    baseline_p95: float,
    *,
    failure_criteria: FailureCriteria = "rate_limit_or_latency",
) -> bool:
    if stats.error_buckets.get("rate_limit", 0) > 0:
        return True
    if stats.success_rate < SUCCESS_RATE_THRESHOLD:
        return True
    if failure_criteria == "rate_limit_or_latency":
        if stats.p95_latency >= LATENCY_MULTIPLIER_THRESHOLD * baseline_p95:
            return True
    return False


def make_prompt_for_token_target(target_tokens: int) -> str:
    filler = (
        "Please summarize the following text in one sentence. "
        "The quick brown fox jumps over the lazy dog. "
    )
    approx_chars = target_tokens * 4
    repeats = max(1, approx_chars // len(filler))
    return (filler * repeats)[:approx_chars]


def make_response_size_prompt(word_count: int) -> str:
    return (
        f"Respond with exactly {word_count} words about your favorite hobby. "
        "Do not include a preamble or explanation."
    )


async def run_sequential(
    client: Google,
    n: int = SEQUENTIAL_REQUESTS,
    question: str = BASELINE_QUESTION,
) -> BatchStats:
    await warmup(client, question)
    start = time.perf_counter()
    results: list[RequestResult] = []
    for _ in range(n):
        results.append(await run_single_request(client, question))
    wall_clock = time.perf_counter() - start
    return aggregate_results(results, concurrency=1, wall_clock_seconds=wall_clock)


async def run_concurrent(
    client: Google,
    concurrency: int,
    question: str = BASELINE_QUESTION,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> BatchStats:
    """Fire `concurrency` requests in a single burst."""
    await warmup(client, question, system_prompt=system_prompt)
    start = time.perf_counter()
    results = await asyncio.gather(
        *[
            run_single_request(client, question, system_prompt=system_prompt)
            for _ in range(concurrency)
        ]
    )
    wall_clock = time.perf_counter() - start
    return aggregate_results(list(results), concurrency=concurrency, wall_clock_seconds=wall_clock)


async def find_rate_limit(
    client: Google,
    baseline_p95: float,
    initial_guess: int,
    *,
    failure_criteria: FailureCriteria = "rate_limit_or_latency",
) -> tuple[int, list[dict]]:
    """Binary search for max concurrent burst size."""
    history: list[dict] = []
    low: int | None = None
    high: int | None = None
    current = max(1, initial_guess)

    print(f"  Establishing bracket from initial guess={initial_guess}...")
    while low is None or high is None:
        stats = await run_concurrent(client, current)
        failed = is_batch_failure(stats, baseline_p95, failure_criteria=failure_criteria)
        history.append(
            {
                "step": "bracket",
                "concurrency": current,
                "failed": failed,
                "stats": asdict(stats),
            }
        )
        print_summary(f"bracket c={current}", stats, failed=failed)

        if failed:
            high = current
            if current == 1:
                raise RuntimeError("All concurrency levels failed, including 1.")
            next_current = max(1, current // 2)
            if low is not None and next_current <= low:
                break
            current = next_current
        else:
            low = current
            next_current = current * 2
            if high is not None and next_current >= high:
                break
            current = next_current

        await cooldown(stats)

    if low is None or high is None:
        if low is None:
            low = 1
        if high is None:
            high = (low or 1) * 2

    print(f"  Bracket established: low={low}, high={high}")

    while True:
        gap = high - low
        relative_gap = gap / high if high > 0 else 0
        if relative_gap <= 0.05 or gap <= 1:
            break

        mid = max(low + 1, (low + high) // 2)
        if mid >= high:
            break

        stats = await run_concurrent(client, mid)
        failed = is_batch_failure(stats, baseline_p95, failure_criteria=failure_criteria)
        history.append(
            {
                "step": "binary_search",
                "concurrency": mid,
                "low": low,
                "high": high,
                "failed": failed,
                "stats": asdict(stats),
            }
        )
        print_summary(f"binary_search c={mid}", stats, failed=failed)

        if failed:
            high = mid
        else:
            low = mid

        await cooldown(stats)

    return low, history


async def run_prompt_size_sweep(
    client: Google,
    concurrency: int,
) -> list[dict]:
    results: list[dict] = []
    for target_tokens in PROMPT_TOKEN_TARGETS:
        question = make_prompt_for_token_target(target_tokens)
        stats = await run_concurrent(client, concurrency, question=question)
        entry = {
            "target_tokens": target_tokens,
            "stats": asdict(stats),
        }
        results.append(entry)
        print_summary(f"prompt_size ~{target_tokens} tokens", stats)
        await cooldown(stats)
    return results


async def run_response_size_sweep(
    client: Google,
    concurrency: int,
) -> list[dict]:
    results: list[dict] = []
    for word_count in RESPONSE_WORD_TARGETS:
        question = make_response_size_prompt(word_count)
        stats = await run_concurrent(client, concurrency, question=question)
        per_token_latency = (
            stats.mean_latency / stats.mean_output_tokens
            if stats.mean_output_tokens > 0
            else 0.0
        )
        entry = {
            "target_words": word_count,
            "latency_per_token": per_token_latency,
            "stats": asdict(stats),
        }
        results.append(entry)
        print_summary(f"response_size {word_count} words", stats)
        await cooldown(stats)
    return results


def print_summary(label: str, stats: BatchStats, *, failed: bool | None = None) -> None:
    status = ""
    if failed is not None:
        status = " FAIL" if failed else " PASS"
    print(
        f"  [{label}]{status} "
        f"ok={stats.successful_requests}/{stats.total_requests} "
        f"p95={stats.p95_latency:.2f}s "
        f"throughput={stats.throughput:.2f} req/s "
        f"errors={stats.error_buckets}"
    )


def save_results(phase: str, payload: dict, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / f"{phase}_{timestamp}.json"
    document = {
        "phase": phase,
        "model": GOOGLE_MODEL,
        "timestamp": timestamp,
        **payload,
    }
    path.write_text(json.dumps(document, indent=2))
    print(f"  Saved results to {path}")
    return path


async def run_phase_single(client: Google, results_dir: Path) -> Path:
    print("\n=== Phase: single request ===")
    result = await run_single_request(client, BASELINE_QUESTION)
    status = "ok" if result.success else "FAIL"
    print(
        f"  [single] {status} "
        f"latency={result.latency:.2f}s "
        f"input_tokens={result.input_tokens} "
        f"output_tokens={result.output_tokens}"
        + (
            f" error={result.error_type}: {result.error_message}"
            if result.error_type
            else ""
        )
    )
    return save_results(
        "single",
        {"question": BASELINE_QUESTION, "result": asdict(result)},
        results_dir,
    )


async def run_phase_sequential(client: Google, results_dir: Path) -> tuple[BatchStats, Path]:
    print("\n=== Phase: sequential baseline ===")
    stats = await run_sequential(client)
    print_summary("sequential", stats)
    path = save_results("sequential", {"stats": asdict(stats)}, results_dir)
    return stats, path


async def run_phase_concurrent(
    client: Google,
    results_dir: Path,
    baseline_p95: float,
    *,
    failure_criteria: FailureCriteria = "rate_limit_or_latency",
) -> tuple[list[dict], Path]:
    print("\n=== Phase: concurrent burst sweep ===")
    sweep: list[dict] = []
    for level in CONCURRENT_LEVELS:
        stats = await run_concurrent(client, level)
        failed = is_batch_failure(stats, baseline_p95, failure_criteria=failure_criteria)
        sweep.append(
            {
                "concurrency": level,
                "failed": failed,
                "stats": asdict(stats),
            }
        )
        print_summary(f"concurrent c={level}", stats, failed=failed)
        await cooldown(stats)

    path = save_results(
        "concurrent",
        {
            "baseline_p95": baseline_p95,
            "failure_criteria": failure_criteria,
            "sweep": sweep,
        },
        results_dir,
    )
    return sweep, path


async def run_phase_rate_limit(
    client: Google,
    results_dir: Path,
    baseline_p95: float,
    initial_guess: int,
    *,
    failure_criteria: FailureCriteria = "rate_limit_or_latency",
) -> tuple[int, Path]:
    print("\n=== Phase: rate limit search ===")
    discovered_limit, history = await find_rate_limit(
        client,
        baseline_p95,
        initial_guess,
        failure_criteria=failure_criteria,
    )
    print(f"  Discovered max concurrency (burst): {discovered_limit}")
    path = save_results(
        "rate_limit",
        {
            "baseline_p95": baseline_p95,
            "failure_criteria": failure_criteria,
            "initial_guess": initial_guess,
            "discovered_limit": discovered_limit,
            "history": history,
        },
        results_dir,
    )
    return discovered_limit, path


async def run_phase_prompt_size(
    client: Google,
    results_dir: Path,
    concurrency: int,
) -> Path:
    print(f"\n=== Phase: prompt size sweep (concurrency={concurrency}) ===")
    sweep = await run_prompt_size_sweep(client, concurrency)
    return save_results(
        "prompt_size",
        {"concurrency": concurrency, "sweep": sweep},
        results_dir,
    )


async def run_phase_response_size(
    client: Google,
    results_dir: Path,
    concurrency: int,
) -> Path:
    print(f"\n=== Phase: response size sweep (concurrency={concurrency}) ===")
    sweep = await run_response_size_sweep(client, concurrency)
    return save_results(
        "response_size",
        {"concurrency": concurrency, "sweep": sweep},
        results_dir,
    )


async def async_main(args: argparse.Namespace) -> int:
    client = Google()
    results_dir = Path(args.results_dir)

    baseline_p95: float | None = args.baseline_p95
    discovered_limit = args.concurrency

    if args.phase == "single":
        await run_phase_single(client, results_dir)
        return 0

    if args.phase in ("all", "sequential"):
        stats, _ = await run_phase_sequential(client, results_dir)
        baseline_p95 = stats.p95_latency
        if args.phase == "sequential":
            return 0
        await cooldown()

    if args.phase in ("all", "concurrent", "rate-limit") and baseline_p95 is None:
        print("Error: baseline P95 required. Run sequential first or pass --baseline-p95.")
        return 1

    if args.phase in ("all", "concurrent"):
        await run_phase_concurrent(
            client,
            results_dir,
            baseline_p95,  # type: ignore[arg-type]
            failure_criteria=args.failure_criteria,
        )
        if args.phase == "concurrent":
            return 0
        await cooldown()

    if args.phase in ("all", "rate-limit"):
        discovered_limit, _ = await run_phase_rate_limit(
            client,
            results_dir,
            baseline_p95,  # type: ignore[arg-type]
            args.initial_guess,
            failure_criteria=args.failure_criteria,
        )
        if args.phase == "rate-limit":
            return 0
        await cooldown()

    if args.phase in ("all", "prompt-size"):
        if discovered_limit is None:
            print("Error: concurrency required. Run rate-limit first or pass --concurrency.")
            return 1
        await run_phase_prompt_size(client, results_dir, discovered_limit)
        if args.phase == "prompt-size":
            return 0
        await cooldown()

    if args.phase in ("all", "response-size"):
        if discovered_limit is None:
            print("Error: concurrency required. Run rate-limit first or pass --concurrency.")
            return 1
        await run_phase_response_size(client, results_dir, discovered_limit)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemini load testing harness")
    parser.add_argument(
        "--phase",
        choices=["all", "single", "sequential", "concurrent", "rate-limit", "prompt-size", "response-size"],
        default="all",
        help="Which test phase to run (default: all)",
    )
    parser.add_argument(
        "--initial-guess",
        type=int,
        default=50,
        help="Initial concurrency guess for rate-limit search (default: 50)",
    )
    parser.add_argument(
        "--failure-criteria",
        choices=["rate_limit", "rate_limit_or_latency"],
        default="rate_limit_or_latency",
        help=(
            "Batch failure rules for concurrent/rate-limit phases: "
            "rate_limit (429 errors or low success rate) or "
            "rate_limit_or_latency (also fails on high p95) "
            "(default: rate_limit_or_latency)"
        ),
    )
    parser.add_argument(
        "--baseline-p95",
        type=float,
        help="Baseline P95 latency in seconds from a prior sequential run",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        help="Discovered concurrency limit for prompt/response size sweeps",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Directory for JSON result files",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        exit_code = 130
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
