"""A bounded-concurrency load harness for the Gemini provider.

Run `source .env` before invoking this script. Start with --dry-run to inspect
the planned stages; do not treat the default ramp as a production limit.
"""

import argparse
import asyncio
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence, TextIO

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from llm import Gemini, LLM, Together

DEFAULT_SYSTEM_PROMPT = (
    "You are an outdoor-gear recommendation assistant. "
    "Give a concise, practical answer and make uncertainty explicit."
)
DEFAULT_USER_PROMPT = (
    "What are five strong trail-running shoe options for wet, rocky trails, "
    "and what type of runner is each best for?"
)
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0


@dataclass
class StageMetrics:
    concurrency: int
    elapsed_seconds: float
    attempted: int
    succeeded: int
    failed: int
    requests_per_second: float
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    latency_ms_p99: float | None
    input_tokens: int
    output_tokens: int
    errors: dict[str, int] = field(default_factory=dict)
    workloads: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class RawRequestResult:
    stage_concurrency: int
    request_number: int
    completed_at: str
    latency_ms: float
    answer: str | None
    input_tokens: int | None
    output_tokens: int | None
    error_type: str | None
    workload_name: str = "default"
    candidate_tokens: int | None = None
    thinking_tokens: int | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class Workload:
    name: str
    weight: int
    system_prompt: str
    user_prompt: str


@dataclass
class WarmupMetrics:
    attempted: int
    succeeded: int
    failed: int
    errors: dict[str, int] = field(default_factory=dict)


def write_raw_result(output: TextIO, result: RawRequestResult) -> None:
    """Write one measured request result without retaining all answers in memory."""
    output.write(json.dumps(asdict(result)) + "\n")


def parse_concurrency(value: str) -> list[int]:
    try:
        stages = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("concurrency values must be integers") from error
    if not stages or any(stage <= 0 for stage in stages):
        raise argparse.ArgumentTypeError("concurrency values must be positive")
    return stages


def filename_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        raise ValueError("test name must contain at least one letter or number")
    return slug


def percentile(values: Sequence[float], percentile_value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile_value)))
    return round(ordered[index], 2)


def make_provider(name: str) -> LLM:
    providers: dict[str, type[LLM]] = {
        "gemini": Gemini,
        "together": Together,
    }
    return providers[name]()


def load_workload_mix(path: Path) -> list[Workload]:
    try:
        manifest = json.loads(path.read_text())
    except OSError as error:
        raise ValueError(f"could not read workload mix: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"workload mix is not valid JSON: {path}") from error
    entries = manifest.get("workloads") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("workload mix must contain a non-empty 'workloads' array")

    workloads: list[Workload] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each workload must be an object")
        if "user_prompt" in entry and "user_prompt_file" in entry:
            raise ValueError("a workload cannot define both user_prompt and user_prompt_file")
        required = {"name", "weight", "system_prompt"}
        if not required.issubset(entry) or not ({"user_prompt", "user_prompt_file"} & set(entry)):
            raise ValueError("each workload needs name, weight, system_prompt, and a user prompt")
        weight = entry["weight"]
        if not isinstance(weight, int) or weight <= 0:
            raise ValueError("workload weights must be positive integers")
        if "user_prompt_file" in entry:
            prompt_path = path.parent / str(entry["user_prompt_file"])
            try:
                user_prompt = prompt_path.read_text()
            except OSError as error:
                raise ValueError(f"could not read workload prompt: {prompt_path}") from error
        else:
            user_prompt = str(entry["user_prompt"])
        workloads.append(
            Workload(
                name=filename_slug(str(entry["name"])),
                weight=weight,
                system_prompt=str(entry["system_prompt"]),
                user_prompt=user_prompt,
            )
        )
    if len({workload.name for workload in workloads}) != len(workloads):
        raise ValueError("workload names must be unique")
    return workloads


def choose_workload(workloads: Sequence[Workload], request_number: int) -> Workload:
    total_weight = sum(workload.weight for workload in workloads)
    step = max(1, round(total_weight * 0.618))
    while math.gcd(step, total_weight) != 1:
        step -= 1
    # A coprime step permutes every slot once per cycle, preserving exact weights
    # without sending each workload as one large contiguous block.
    position = ((request_number - 1) * step) % total_weight
    for workload in workloads:
        if position < workload.weight:
            return workload
        position -= workload.weight
    raise AssertionError("weighted workload selection fell through")


async def warm_up(
    provider: LLM,
    count: int,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    request_timeout_seconds: float,
    options: LLM.GenerationOptions | None = None,
    workloads: Sequence[Workload] | None = None,
) -> WarmupMetrics:
    errors: Counter[str] = Counter()
    succeeded = failed = 0
    for index in range(count):
        workload = choose_workload(workloads, index + 1) if workloads else None
        try:
            async with asyncio.timeout(request_timeout_seconds):
                await provider.ask_generic_question(
                    workload.system_prompt if workload else system_prompt,
                    workload.user_prompt if workload else user_prompt,
                    temperature,
                    options,
                )
        except Exception as error:
            failed += 1
            errors[type(error).__name__] += 1
        else:
            succeeded += 1
    return WarmupMetrics(
        attempted=count,
        succeeded=succeeded,
        failed=failed,
        errors=dict(errors),
    )


async def run_stage(
    provider: LLM,
    concurrency: int,
    duration_seconds: float,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    request_timeout_seconds: float,
    raw_results: TextIO,
    options: LLM.GenerationOptions | None = None,
    workloads: Sequence[Workload] | None = None,
) -> StageMetrics:
    latencies_ms: list[float] = []
    errors: Counter[str] = Counter()
    workload_attempts: Counter[str] = Counter()
    workload_successes: Counter[str] = Counter()
    workload_failures: Counter[str] = Counter()
    workload_latencies: dict[str, list[float]] = {
        workload.name: [] for workload in workloads or []
    }
    attempted = succeeded = failed = input_tokens = output_tokens = 0
    started_at = time.monotonic()
    deadline = started_at + duration_seconds

    async def worker() -> None:
        nonlocal attempted, succeeded, failed, input_tokens, output_tokens
        while time.monotonic() < deadline:
            attempted += 1
            request_number = attempted
            workload = choose_workload(workloads, request_number) if workloads else None
            workload_name = workload.name if workload else "default"
            workload_attempts[workload_name] += 1
            request_started_at = time.monotonic()
            try:
                async with asyncio.timeout(request_timeout_seconds):
                    response = await provider.ask_generic_question(
                        workload.system_prompt if workload else system_prompt,
                        workload.user_prompt if workload else user_prompt,
                        temperature,
                        options,
                    )
            except Exception as error:  # The report must preserve all failure types.
                latency_ms = round((time.monotonic() - request_started_at) * 1000, 2)
                failed += 1
                workload_failures[workload_name] += 1
                errors[type(error).__name__] += 1
                write_raw_result(
                    raw_results,
                    RawRequestResult(
                        stage_concurrency=concurrency,
                        request_number=request_number,
                        completed_at=datetime.now(UTC).isoformat(),
                        latency_ms=latency_ms,
                        answer=None,
                        input_tokens=None,
                        output_tokens=None,
                        error_type=type(error).__name__,
                        workload_name=workload_name,
                    ),
                )
            else:
                latency_ms = (time.monotonic() - request_started_at) * 1000
                succeeded += 1
                workload_successes[workload_name] += 1
                input_tokens += response.input_tokens
                output_tokens += response.output_tokens
                latencies_ms.append(latency_ms)
                workload_latencies.setdefault(workload_name, []).append(latency_ms)
                write_raw_result(
                    raw_results,
                    RawRequestResult(
                        stage_concurrency=concurrency,
                        request_number=request_number,
                        completed_at=datetime.now(UTC).isoformat(),
                        latency_ms=round(latency_ms, 2),
                        answer=response.answer,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        error_type=None,
                        workload_name=workload_name,
                        candidate_tokens=response.candidate_tokens,
                        thinking_tokens=response.thinking_tokens,
                        finish_reason=response.finish_reason,
                    ),
                )

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed_seconds = time.monotonic() - started_at
    return StageMetrics(
        concurrency=concurrency,
        elapsed_seconds=round(elapsed_seconds, 2),
        attempted=attempted,
        succeeded=succeeded,
        failed=failed,
        requests_per_second=round(succeeded / elapsed_seconds, 3) if elapsed_seconds else 0,
        latency_ms_p50=percentile(latencies_ms, 0.50),
        latency_ms_p95=percentile(latencies_ms, 0.95),
        latency_ms_p99=percentile(latencies_ms, 0.99),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        errors=dict(errors),
        workloads={
            name: {
                "attempted": workload_attempts[name],
                "succeeded": workload_successes[name],
                "failed": workload_failures[name],
                "latency_ms_p50": percentile(workload_latencies.get(name, []), 0.50),
                "latency_ms_p95": percentile(workload_latencies.get(name, []), 0.95),
                "latency_ms_p99": percentile(workload_latencies.get(name, []), 0.99),
            }
            for name in workload_attempts
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=parse_concurrency, default=[1, 5, 10, 25, 50, 100])
    parser.add_argument("--duration-seconds", type=float, default=120)
    parser.add_argument("--warmup-requests", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help="Per-request deadline; timed-out calls are recorded as failures.",
    )
    parser.add_argument("--provider", choices=("gemini", "together"), default="gemini")
    parser.add_argument("--test-name", default="ad-hoc", help="Label used in result filenames.")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user-prompt", default=DEFAULT_USER_PROMPT)
    parser.add_argument(
        "--workload-mix",
        type=Path,
        help="Weighted workload JSON; overrides the single system/user prompt per request.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("load_results"))
    parser.add_argument("--suite", type=Path, help="Run cases from a JSON suite manifest sequentially.")
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        help="Override the pause between suite cases.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without calling Vertex AI.")
    return parser


def build_plan(args: argparse.Namespace, test_name: str) -> dict[str, Any]:
    plan = {
        "concurrency_stages": args.concurrency,
        "duration_seconds_per_stage": args.duration_seconds,
        "warmup_requests": args.warmup_requests,
        "temperature": args.temperature,
        "request_timeout_seconds": args.request_timeout_seconds,
        "provider": args.provider,
        "test_name": test_name,
        "system_prompt": args.system_prompt,
        "user_prompt": args.user_prompt,
        "max_output_tokens": args.max_output_tokens,
        "thinking_budget": args.thinking_budget,
    }
    workloads = getattr(args, "workloads", None)
    if workloads:
        plan["workloads"] = [asdict(workload) for workload in workloads]
        plan["workload_mix_file"] = str(args.workload_mix)
    return plan


def load_suite(path: Path) -> dict[str, Any]:
    try:
        suite = json.loads(path.read_text())
    except OSError as error:
        raise ValueError(f"could not read suite manifest: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"suite manifest is not valid JSON: {path}") from error

    if not isinstance(suite, dict) or not isinstance(suite.get("cases"), list):
        raise ValueError("suite manifest must contain a 'cases' array")
    if not suite["cases"]:
        raise ValueError("suite manifest must contain at least one case")
    if not all(isinstance(case, dict) for case in suite["cases"]):
        raise ValueError("each suite case must be an object")

    suite["name"] = filename_slug(str(suite.get("name", path.stem)))
    cooldown = suite.get("cooldown_seconds", 0)
    if not isinstance(cooldown, (int, float)) or cooldown < 0:
        raise ValueError("suite cooldown_seconds must be a non-negative number")
    suite["cooldown_seconds"] = float(cooldown)
    return suite


def suite_case_arguments(
    base_args: argparse.Namespace, case: dict[str, Any], manifest_path: Path
) -> argparse.Namespace:
    allowed_keys = {
        "test_name",
        "provider",
        "concurrency",
        "duration_seconds",
        "warmup_requests",
        "temperature",
        "max_output_tokens",
        "thinking_budget",
        "request_timeout_seconds",
        "system_prompt",
        "user_prompt",
        "user_prompt_file",
        "workload_mix_file",
    }
    unexpected_keys = set(case) - allowed_keys
    if unexpected_keys:
        raise ValueError(f"unsupported suite case fields: {', '.join(sorted(unexpected_keys))}")
    if "test_name" not in case:
        raise ValueError("each suite case must define test_name")
    if "user_prompt" in case and "user_prompt_file" in case:
        raise ValueError("a suite case cannot define both user_prompt and user_prompt_file")
    if "workload_mix_file" in case and ({"user_prompt", "user_prompt_file"} & set(case)):
        raise ValueError("a mixed-workload case cannot also define a single user prompt")

    case_args = argparse.Namespace(**vars(base_args))
    for key, value in case.items():
        if key not in ("user_prompt_file", "workload_mix_file"):
            setattr(case_args, key, value)
    if "user_prompt_file" in case:
        prompt_path = manifest_path.parent / str(case["user_prompt_file"])
        try:
            case_args.user_prompt = prompt_path.read_text()
        except OSError as error:
            raise ValueError(f"could not read user_prompt_file: {prompt_path}") from error
    if "workload_mix_file" in case:
        case_args.workload_mix = manifest_path.parent / str(case["workload_mix_file"])
        case_args.workloads = load_workload_mix(case_args.workload_mix)

    if case_args.provider not in ("gemini", "together"):
        raise ValueError(f"unsupported provider: {case_args.provider}")
    if (
        not isinstance(case_args.concurrency, list)
        or not case_args.concurrency
        or any(not isinstance(stage, int) or stage <= 0 for stage in case_args.concurrency)
    ):
        raise ValueError("suite case concurrency must be an array of positive integers")
    if not isinstance(case_args.duration_seconds, (int, float)) or case_args.duration_seconds <= 0:
        raise ValueError("suite case duration_seconds must be positive")
    if not isinstance(case_args.warmup_requests, int) or case_args.warmup_requests < 0:
        raise ValueError("suite case warmup_requests cannot be negative")
    if (
        not isinstance(case_args.request_timeout_seconds, (int, float))
        or case_args.request_timeout_seconds <= 0
    ):
        raise ValueError("suite case request_timeout_seconds must be positive")
    if case_args.max_output_tokens is not None and case_args.max_output_tokens <= 0:
        raise ValueError("suite case max_output_tokens must be positive")
    if case_args.thinking_budget is not None and case_args.thinking_budget < 0:
        raise ValueError("suite case thinking_budget cannot be negative")
    return case_args


async def run_case(args: argparse.Namespace) -> Path | None:
    if args.duration_seconds <= 0 or args.warmup_requests < 0:
        raise ValueError("duration must be positive and warmup requests cannot be negative")
    if args.request_timeout_seconds <= 0:
        raise ValueError("request timeout must be positive")
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        raise ValueError("max output tokens must be positive")
    if args.thinking_budget is not None and args.thinking_budget < 0:
        raise ValueError("thinking budget cannot be negative")
    if args.provider != "gemini" and args.thinking_budget is not None:
        raise ValueError("thinking budget is only supported by the Gemini provider")
    if args.workload_mix and not getattr(args, "workloads", None):
        args.workloads = load_workload_mix(args.workload_mix)
    workloads = getattr(args, "workloads", None)
    options = LLM.GenerationOptions(
        max_output_tokens=args.max_output_tokens,
        thinking_budget=args.thinking_budget,
    )
    test_name = filename_slug(args.test_name)
    plan = build_plan(args, test_name)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return None

    args.results_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now(UTC)
    raw_output_path = args.results_dir / (
        f"{test_name}-{run_timestamp:%Y%m%dT%H%M%SZ}-responses.jsonl"
    )
    provider = make_provider(args.provider)
    with raw_output_path.open("w") as raw_results:
        warmup = await warm_up(
            provider,
            args.warmup_requests,
            args.system_prompt,
            args.user_prompt,
            args.temperature,
            args.request_timeout_seconds,
            options,
            workloads,
        )
        stages = [
            asdict(
                await run_stage(
                    provider,
                    stage,
                    args.duration_seconds,
                    args.system_prompt,
                    args.user_prompt,
                    args.temperature,
                    args.request_timeout_seconds,
                    raw_results,
                    options,
                    workloads,
                )
            )
            for stage in args.concurrency
        ]
    report = {
        "started_at": run_timestamp.isoformat(),
        "workload": "custom_text_generation",
        "plan": plan,
        "warmup": asdict(warmup),
        "raw_response_file": raw_output_path.name,
        "raw_response_format": "JSON Lines; one measured request result per line.",
        "stages": stages,
        "notes": [
            "No retries are configured by this scaffold.",
            f"Requests exceeding {args.request_timeout_seconds} seconds are recorded as failures.",
            "Warm-up failures are recorded separately and do not prevent the measured stage from running.",
            "Review errors and tail latency before choosing a concurrency limit.",
        ],
    }
    output_path = args.results_dir / f"{test_name}-{run_timestamp:%Y%m%dT%H%M%SZ}.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote results to {output_path}")
    return output_path


async def run_suite(args: argparse.Namespace) -> Path | None:
    suite = load_suite(args.suite)
    case_args = [
        suite_case_arguments(args, case, args.suite)
        for case in suite["cases"]
    ]
    case_names = [filename_slug(case.test_name) for case in case_args]
    if len(case_names) != len(set(case_names)):
        raise ValueError("suite case test_name values must be unique")
    cooldown_seconds = (
        args.cooldown_seconds
        if args.cooldown_seconds is not None
        else suite["cooldown_seconds"]
    )
    if cooldown_seconds < 0:
        raise ValueError("cooldown seconds cannot be negative")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "suite_name": suite["name"],
                    "cooldown_seconds": cooldown_seconds,
                    "cases": [build_plan(case, filename_slug(case.test_name)) for case in case_args],
                },
                indent=2,
            )
        )
        return None

    args.results_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    results: list[dict[str, str]] = []
    for index, case in enumerate(case_args):
        try:
            output_path = await run_case(case)
        except Exception as error:
            results.append(
                {
                    "test_name": filename_slug(case.test_name),
                    "status": "failed",
                    "error_type": type(error).__name__,
                }
            )
        else:
            results.append(
                {
                    "test_name": filename_slug(case.test_name),
                    "status": "completed",
                    "summary_file": output_path.name if output_path else "",
                }
            )
        if index < len(case_args) - 1 and cooldown_seconds:
            await asyncio.sleep(cooldown_seconds)

    suite_output_path = args.results_dir / (
        f"suite-{suite['name']}-{started_at:%Y%m%dT%H%M%SZ}.json"
    )
    suite_output_path.write_text(
        json.dumps(
            {
                "suite_name": suite["name"],
                "started_at": started_at.isoformat(),
                "cooldown_seconds": cooldown_seconds,
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote suite index to {suite_output_path}")
    return suite_output_path


async def main(args: argparse.Namespace) -> Path | None:
    if args.suite:
        return await run_suite(args)
    return await run_case(args)


if __name__ == "__main__":
    asyncio.run(main(build_parser().parse_args()))
