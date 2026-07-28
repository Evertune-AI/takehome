"""Shared harness for parallelism-sweep load tests used by the benchmark experiments."""
import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil
from google.genai.errors import APIError

from llm import LLM, GeminiBlockedResponseError
from tests.performance.utils.cost_tracker import CostTracker
from tests.performance.utils.jsonl_writer import JsonlWriter

PROMPTS_PATH = Path(__file__).parent / "prompts" / "prompts.json"

TEMPERATURE = 1.0
WARMUP_REQUESTS_CAP = 10

# Sample client resource usage during each level.
RESOURCE_SAMPLE_INTERVAL_SECONDS = 2.0

SYSTEM_PROMPT = """
You are a knowledgeable assistant.
Answer the user's question factually and concisely.
When recommending products, companies, or services, provide your recommendations in ranked order and use a consistent response structure.
"""

_REQUIRED_PROMPT_FIELDS = {"id", "category", "question"}


def load_prompts() -> list[dict]:
    prompts = json.loads(PROMPTS_PATH.read_text())
    if not prompts:
        raise ValueError(f"{PROMPTS_PATH} contains no prompts")
    for prompt in prompts:
        missing = _REQUIRED_PROMPT_FIELDS - prompt.keys()
        if missing:
            raise ValueError(f"Prompt {prompt} is missing required field(s): {missing}")
    ids = [prompt["id"] for prompt in prompts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Prompt ids must be unique, got: {ids}")
    return prompts


def _error_scope(exc: Exception) -> str:
    """Classifies a failure as provider, client_pool, or transport."""
    if isinstance(exc, httpx.PoolTimeout):
        return "client_pool"
    if isinstance(exc, httpx.TransportError):
        return "transport"
    return "provider"


def _error_outcome(exc: Exception, cost_tracker: CostTracker) -> dict:
    if isinstance(exc, GeminiBlockedResponseError):
        input_tokens, output_tokens = exc.input_tokens, exc.output_tokens
        cost = cost_tracker.estimate_cost(input_tokens, output_tokens)
    else:
        input_tokens, output_tokens = None, None
        cost = 0.0
    return {
        "success": False,
        "http_status": getattr(exc, "code", None),
        "error_class": type(exc).__name__,
        "error_scope": _error_scope(exc),
        "error_message": str(exc)[:500],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost,
        "answer": None,
    }


def _success_outcome(result: LLM.SimpleResponse, cost_tracker: CostTracker) -> dict:
    cost = cost_tracker.estimate_cost(result.input_tokens, result.output_tokens)
    return {
        "success": True,
        "http_status": 200,
        "error_class": None,
        "error_scope": None,
        "error_message": None,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "estimated_cost_usd": cost,
        "answer": result.answer,
    }


class InFlightTracker:
    """Tracks in-flight requests and peak concurrency."""
    def __init__(self):
        self.current = 0
        self.max_seen = 0
        self.total_started = 0

    def start(self) -> None:
        self.current += 1
        self.max_seen = max(self.max_seen, self.current)
        self.total_started += 1

    def finish(self) -> None:
        self.current -= 1


async def run_one_request(
    llm: LLM, prompts: list[dict], parallelism: int, level_id: int, index: int,
    run_id: str, writer: JsonlWriter, cost_tracker: CostTracker, phase: str, in_flight: InFlightTracker,
) -> None:
    prompt = prompts[index % len(prompts)]
    # Use level_id since parallelism values may repeat.
    request_id = f"{run_id}-L{level_id}-{phase}-{index}"

    ts_start = time.time()
    t0 = time.monotonic()
    record = {
        "request_id": request_id,
        "level_id": level_id,
        "parallelism": parallelism,
        "prompt_id": prompt["id"],
        "category": prompt["category"],
        "phase": phase,
    }
    in_flight.start()
    try:
        try:
            result = await llm.ask_generic_question(
                system_prompt=SYSTEM_PROMPT,
                question=prompt["question"],
                temperature=TEMPERATURE,
            )
        except (GeminiBlockedResponseError, APIError, httpx.TransportError) as exc:
            # Record expected request failures without aborting the run.
            timestamp_end = time.time()
            latency_ms = (time.monotonic() - t0) * 1000
            outcome = _error_outcome(exc, cost_tracker)
        else:
            timestamp_end = time.time()
            latency_ms = (time.monotonic() - t0) * 1000
            outcome = _success_outcome(result, cost_tracker)
    finally:
        in_flight.finish()

    cost_tracker.record(outcome["estimated_cost_usd"])
    record.update({
        "timestamp_start": ts_start,
        "timestamp_end": timestamp_end,
        "latency_ms": latency_ms,
        **outcome,
    })
    await writer.write(record)


async def run_warmup(
    llm: LLM, prompts: list[dict], parallelism: int, level_id: int,
    run_id: str, writer: JsonlWriter, cost_tracker: CostTracker,
) -> int:
    """Warms up connections before timed measurement."""
    count = min(parallelism, WARMUP_REQUESTS_CAP)
    in_flight = InFlightTracker()
    await asyncio.gather(*(
        run_one_request(
            llm, prompts, parallelism, level_id, index, run_id, writer, cost_tracker,
            phase="warmup", in_flight=in_flight,
        )
        for index in range(count)
    ))
    return count


async def run_level_for_duration(
    llm: LLM, prompts: list[dict], parallelism: int, level_id: int, duration_seconds: float,
    run_id: str, writer: JsonlWriter, cost_tracker: CostTracker, in_flight: InFlightTracker,
) -> int:
    """Runs exactly `parallelism` worker coroutines until `duration_seconds`
    has elapsed."""
    deadline = time.monotonic() + duration_seconds
    request_count = 0

    async def worker() -> None:
        nonlocal request_count
        while time.monotonic() < deadline:
            index = request_count
            request_count += 1
            await run_one_request(
                llm, prompts, parallelism, level_id, index, run_id, writer, cost_tracker,
                phase="measured", in_flight=in_flight,
            )

    await asyncio.gather(*(worker() for _ in range(parallelism)))
    return request_count


async def monitor_resources(parallelism: int, level_id: int, samples: list[dict]) -> None:
    """Samples client resource usage until cancelled."""
    process = psutil.Process()
    process.cpu_percent()  # first call always returns 0.0 -- primes it, discarded

    while True:
        loop_start = time.monotonic()
        await asyncio.sleep(RESOURCE_SAMPLE_INTERVAL_SECONDS)
        event_loop_lag_ms = (time.monotonic() - loop_start - RESOURCE_SAMPLE_INTERVAL_SECONDS) * 1000
        samples.append({
            "timestamp": time.time(),
            "level_id": level_id,
            "parallelism": parallelism,
            "cpu_percent": process.cpu_percent(),
            "rss_mb": process.memory_info().rss / (1024 * 1024),
            "open_fds": process.num_fds(),
            "event_loop_lag_ms": max(event_loop_lag_ms, 0.0),
        })


def _resource_peaks(resource_samples: list[dict], level_id: int) -> dict:
    """Returns peak resource usage for a level."""
    level_samples = [s for s in resource_samples if s["level_id"] == level_id]
    return {
        "peak_cpu_percent": max((s["cpu_percent"] for s in level_samples), default=None),
        "peak_rss_mb": max((s["rss_mb"] for s in level_samples), default=None),
        "peak_open_fds": max((s["open_fds"] for s in level_samples), default=None),
        "peak_event_loop_lag_ms": max((s["event_loop_lag_ms"] for s in level_samples), default=None),
    }


def write_manifest(
    path: Path, parallelism_levels: list[int], duration_seconds_per_level: float, run_id: str,
    cost_tracker: CostTracker, llm: LLM | None, level_summaries: list[dict], retries_enabled: bool,
) -> None:
    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "google_genai_version": importlib.metadata.version("google-genai"),
        "model": llm.model_name() if llm is not None else None,
        "project": os.getenv("GOOGLE_CLOUD_PROJECT", "evertune-tests"),
        "location": os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        "parallelism_levels": parallelism_levels,
        "duration_seconds_per_level": duration_seconds_per_level,
        "temperature": TEMPERATURE,
        "retries_enabled": retries_enabled,
        "levels": level_summaries,
        "warmup_request_cap": WARMUP_REQUESTS_CAP,
        "total_requests": cost_tracker.total_requests,
        "total_estimated_cost_usd": round(cost_tracker.total_cost_usd, 4),
    }
    path.write_text(json.dumps(manifest, indent=2))


async def run_experiment(
    parallelism_levels: list[int], duration_seconds_per_level: float, cost_tracker: CostTracker, run_id: str,
    results_dir: Path, llm_factory: Callable[[int], LLM], retries_enabled: bool,
) -> None:
    """Runs a benchmark experiment using the provided LLM factory."""
    prompts = load_prompts()
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_path = run_dir / "raw.jsonl"
    resource_samples_path = run_dir / "resource_samples.jsonl"
    llm: LLM | None = None
    level_summaries = []
    resource_samples: list[dict] = []

    # Always persist partial results.
    try:
        async with JsonlWriter(raw_path) as writer:
            for level_id, parallelism in enumerate(parallelism_levels):
                llm = llm_factory(parallelism)
                monitor_task = None
                warmup_count = None
                in_flight = InFlightTracker()
                level_started = time.monotonic()

                try:
                    try:
                        warmup_count = await run_warmup(
                            llm, prompts, parallelism, level_id, run_id, writer, cost_tracker
                        )
                        print(
                            f"Parallelism {parallelism}: {warmup_count} warmup requests done "
                            "(untimed, phase=warmup)."
                        )

                        monitor_task = asyncio.create_task(
                            monitor_resources(parallelism, level_id, resource_samples)
                        )
                        level_started = time.monotonic()
                        measured_request_count = await run_level_for_duration(
                            llm, prompts, parallelism, level_id, duration_seconds_per_level, run_id, writer,
                            cost_tracker, in_flight,
                        )
                        level_elapsed_seconds = time.monotonic() - level_started
                    finally:
                        if monitor_task is not None:
                            monitor_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await monitor_task
                        await llm.aclose()
                except Exception as exc:
                    level_summaries.append({
                        "level_id": level_id,
                        "parallelism": parallelism,
                        "aborted": True,
                        "error_class": type(exc).__name__,
                        "error_message": str(exc)[:500],
                        "warmup_request_count": warmup_count,
                        "configured_duration_seconds": duration_seconds_per_level,
                        "actual_elapsed_seconds": round(time.monotonic() - level_started, 3),
                        # Best available count before abort.
                        "requests_attempted": in_flight.total_started,
                        "max_in_flight": in_flight.max_seen,
                        **_resource_peaks(resource_samples, level_id),
                    })
                    raise

                level_summaries.append({
                    "level_id": level_id,
                    "parallelism": parallelism,
                    "warmup_request_count": warmup_count,
                    "configured_duration_seconds": duration_seconds_per_level,
                    "actual_elapsed_seconds": round(level_elapsed_seconds, 3),
                    "measured_request_count": measured_request_count,
                    "max_in_flight": in_flight.max_seen,
                    **_resource_peaks(resource_samples, level_id),
                })
                print(
                    f"Parallelism {parallelism} done: {measured_request_count} requests measured, "
                    f"{level_elapsed_seconds:.1f}s actual elapsed ({duration_seconds_per_level:.0f}s configured). "
                    f"total_requests={cost_tracker.total_requests} total_cost=${cost_tracker.total_cost_usd:.4f}"
                )
    finally:
        write_manifest(
            run_dir / "manifest.json", parallelism_levels, duration_seconds_per_level, run_id, cost_tracker,
            llm, level_summaries, retries_enabled,
        )
        resource_samples_path.write_text(
            "\n".join(json.dumps(sample) for sample in resource_samples) + ("\n" if resource_samples else "")
        )
        print(f"Wrote {raw_path}, manifest.json, and resource_samples.jsonl")


def print_run_summary(parallelism_levels: list[int], duration_seconds_per_level: float) -> None:

    print(f"Parallelism levels: {parallelism_levels}")
    print(f"Duration per level: {duration_seconds_per_level:.0f}s")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parallelism-levels", default="1,5,10,25,50,100", help="Comma-separated parallelism levels to sweep"
    )
    parser.add_argument(
        "--duration-seconds-per-level", type=float, default=30.0,
        help="Wall-clock seconds to run each parallelism level for",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Stop after printing the run summary (always printed); make no requests",
    )
    return parser


def run_cli(
    parser: argparse.ArgumentParser, results_dir: Path, llm_factory: Callable[[int], LLM], retries_enabled: bool,
) -> None:
    """Shared CLI entry point for every parallelism-sweep experiment --
    level-list/duration validation, dry-run handling, and run_id/cost_tracker
    setup are identical regardless of which LLM factory or results directory
    a given experiment uses."""
    args = parser.parse_args()
    parallelism_levels = [int(x.strip()) for x in args.parallelism_levels.split(",")]

    if not parallelism_levels or any(level <= 0 for level in parallelism_levels):
        parser.error("All parallelism levels must be positive integers.")
    if args.duration_seconds_per_level <= 0:
        parser.error("--duration-seconds-per-level must be greater than zero.")

    print_run_summary(parallelism_levels, args.duration_seconds_per_level)
    if args.dry_run:
        return

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cost_tracker = CostTracker()
    asyncio.run(run_experiment(
        parallelism_levels, args.duration_seconds_per_level, cost_tracker, run_id,
        results_dir, llm_factory, retries_enabled,
    ))
