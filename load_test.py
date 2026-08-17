import argparse
import asyncio
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from llm import Gemini, LLM


SYSTEM_PROMPT = "Answer accurately and concisely in no more than three sentences."
PROMPTS = (
    "Explain the difference between latency and throughput in a web service.",
    "Summarize why exponential backoff is useful for transient API errors.",
    "Name three signals that help assess whether an API is production-ready.",
    "Describe one tradeoff between on-demand and provisioned model capacity.",
    "What does a p95 latency measurement tell an engineer?",
)


@dataclass(frozen=True)
class RequestResult:
    request_id: int
    prompt_id: int
    started_offset_seconds: float
    success: bool
    latency_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    answer_characters: int = 0
    answer: str | None = None
    attempts: int = 1
    retries: int = 0
    retry_delay_seconds: float = 0.0
    retry_error_codes: tuple[int | None, ...] = ()
    retry_error_statuses: tuple[str | None, ...] = ()
    error_type: str | None = None
    error_message: str | None = None
    error_code: int | None = None
    error_status: str | None = None
    candidate_finish_reasons: tuple[str | None, ...] = ()
    candidate_finish_messages: tuple[str | None, ...] = ()
    prompt_block_reason: str | None = None
    prompt_block_message: str | None = None


@dataclass(frozen=True)
class AttemptResult:
    response: LLM.SimpleResponse | None
    error: Exception | None
    attempts: int
    retries: int
    retry_delay_seconds: float
    retry_error_codes: tuple[int | None, ...]
    retry_error_statuses: tuple[str | None, ...]


def percentile(values: Sequence[float], percentage: float) -> float | None:
    if not 0 <= percentage <= 100:
        raise ValueError("percentage must be between 0 and 100")
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil((percentage / 100) * len(ordered)) - 1
    return ordered[max(0, rank)]


def latency_summary(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "min": min(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else None,
    }


def display_value(value: object | None) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value))


def is_retryable(error: Exception) -> bool:
    code = getattr(error, "code", None)
    return code == 429 or (isinstance(code, int) and 500 <= code < 600)


def failed_response_tokens(error: Exception) -> tuple[int, int, int]:
    response = getattr(error, "response", None)
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    return (
        getattr(usage, "prompt_token_count", None) or 0,
        getattr(usage, "candidates_token_count", None) or 0,
        getattr(usage, "thoughts_token_count", None) or 0,
    )


def _validate_configuration(
    *,
    requests: int,
    concurrency: int,
    prompts: Sequence[str],
    timeout_seconds: float,
    warmup_requests: int,
    max_retries: int,
    retry_base_delay_seconds: float,
    retry_max_delay_seconds: float,
) -> None:
    if requests < 1:
        raise ValueError("requests must be positive")
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if not prompts:
        raise ValueError("at least one prompt is required")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if warmup_requests < 0:
        raise ValueError("warmup_requests must not be negative")
    if max_retries < 0:
        raise ValueError("max_retries must not be negative")
    if retry_base_delay_seconds < 0:
        raise ValueError("retry_base_delay_seconds must not be negative")
    if retry_max_delay_seconds < 0:
        raise ValueError("retry_max_delay_seconds must not be negative")


async def _ask_with_retries(
    provider: LLM,
    prompt: str,
    *,
    temperature: float,
    timeout_seconds: float,
    max_retries: int,
    retry_base_delay_seconds: float,
    retry_max_delay_seconds: float,
) -> AttemptResult:
    attempts = 0
    retries = 0
    retry_delay_seconds = 0.0
    retry_error_codes: list[int | None] = []
    retry_error_statuses: list[str | None] = []

    while True:
        attempts += 1
        try:
            async with asyncio.timeout(timeout_seconds):
                response = await provider.ask_generic_question(
                    SYSTEM_PROMPT,
                    prompt,
                    temperature,
                )
            return AttemptResult(
                response=response,
                error=None,
                attempts=attempts,
                retries=retries,
                retry_delay_seconds=retry_delay_seconds,
                retry_error_codes=tuple(retry_error_codes),
                retry_error_statuses=tuple(retry_error_statuses),
            )
        except Exception as error:
            if not is_retryable(error) or retries >= max_retries:
                return AttemptResult(
                    response=None,
                    error=error,
                    attempts=attempts,
                    retries=retries,
                    retry_delay_seconds=retry_delay_seconds,
                    retry_error_codes=tuple(retry_error_codes),
                    retry_error_statuses=tuple(retry_error_statuses),
                )

            retry_error_codes.append(getattr(error, "code", None))
            retry_error_statuses.append(getattr(error, "status", None))
            maximum_delay = min(
                retry_max_delay_seconds,
                retry_base_delay_seconds * (2**retries),
            )
            delay = random.uniform(0, maximum_delay)
            retry_delay_seconds += delay
            retries += 1
            await asyncio.sleep(delay)


def _failed_request_result(
    *,
    request_id: int,
    prompt_id: int,
    request_started: float,
    measured_started: float,
    error: Exception,
    attempt: AttemptResult | None,
) -> RequestResult:
    input_tokens, output_tokens, thinking_tokens = failed_response_tokens(error)
    return RequestResult(
        request_id=request_id,
        prompt_id=prompt_id,
        started_offset_seconds=request_started - measured_started,
        success=False,
        latency_seconds=time.perf_counter() - request_started,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        attempts=attempt.attempts if attempt is not None else 1,
        retries=attempt.retries if attempt is not None else 0,
        retry_delay_seconds=(
            attempt.retry_delay_seconds if attempt is not None else 0.0
        ),
        retry_error_codes=(attempt.retry_error_codes if attempt is not None else ()),
        retry_error_statuses=(
            attempt.retry_error_statuses if attempt is not None else ()
        ),
        error_type=type(error).__name__,
        error_message=str(error)[:500],
        error_code=getattr(error, "code", None),
        error_status=getattr(error, "status", None),
        candidate_finish_reasons=tuple(
            display_value(reason)
            for reason in getattr(error, "candidate_finish_reasons", ())
        ),
        candidate_finish_messages=tuple(
            getattr(error, "candidate_finish_messages", ())
        ),
        prompt_block_reason=display_value(
            getattr(error, "prompt_block_reason", None)
        ),
        prompt_block_message=getattr(error, "prompt_block_message", None),
    )


async def run_load_test(
    provider: LLM,
    *,
    requests: int,
    concurrency: int,
    prompts: Sequence[str] = PROMPTS,
    workload_name: str = "short_answers",
    temperature: float = 0.2,
    timeout_seconds: float = 30.0,
    warmup_requests: int = 0,
    project: str | None = None,
    location: str = "us-central1",
    model: str = "gemini-2.5-flash",
    thinking_budget: int | None = None,
    max_output_tokens: int | None = None,
    include_answers: bool = False,
    max_retries: int = 0,
    retry_base_delay_seconds: float = 0.5,
    retry_max_delay_seconds: float = 8.0,
) -> dict:
    _validate_configuration(
        requests=requests,
        concurrency=concurrency,
        prompts=prompts,
        timeout_seconds=timeout_seconds,
        warmup_requests=warmup_requests,
        max_retries=max_retries,
        retry_base_delay_seconds=retry_base_delay_seconds,
        retry_max_delay_seconds=retry_max_delay_seconds,
    )

    async def ask(prompt: str) -> AttemptResult:
        return await _ask_with_retries(
            provider,
            prompt,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay_seconds=retry_base_delay_seconds,
            retry_max_delay_seconds=retry_max_delay_seconds,
        )

    started_at = datetime.now(timezone.utc).isoformat()
    experiment_started = time.perf_counter()
    warmup_latencies: list[float] = []
    warmup_input_tokens = 0
    warmup_output_tokens = 0
    warmup_thinking_tokens = 0
    warmup_attempts = 0
    warmup_retries = 0
    warmup_retry_delay_seconds = 0.0
    warmup_started = time.perf_counter()
    for request_id in range(warmup_requests):
        request_started = time.perf_counter()
        try:
            attempt = await ask(prompts[request_id % len(prompts)])
        except Exception as error:
            raise RuntimeError(
                f"warm-up request {request_id} failed: {error}"
            ) from error
        if attempt.error is not None:
            raise RuntimeError(
                f"warm-up request {request_id} failed: {attempt.error}"
            ) from attempt.error
        response = attempt.response
        assert response is not None
        warmup_latencies.append(time.perf_counter() - request_started)
        warmup_input_tokens += response.input_tokens
        warmup_output_tokens += response.output_tokens
        warmup_thinking_tokens += response.thinking_tokens
        warmup_attempts += attempt.attempts
        warmup_retries += attempt.retries
        warmup_retry_delay_seconds += attempt.retry_delay_seconds
    warmup_duration = time.perf_counter() - warmup_started

    results: list[RequestResult] = []
    measured_started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    async def worker(worker_id: int) -> None:
        for request_id in range(worker_id, requests, concurrency):
            prompt_id = request_id % len(prompts)
            request_started = time.perf_counter()
            attempt: AttemptResult | None = None
            try:
                attempt = await ask(prompts[prompt_id])
                if attempt.error is not None:
                    raise attempt.error
                response = attempt.response
                assert response is not None
                results.append(
                    RequestResult(
                        request_id=request_id,
                        prompt_id=prompt_id,
                        started_offset_seconds=request_started - started,
                        success=True,
                        latency_seconds=time.perf_counter() - request_started,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        thinking_tokens=response.thinking_tokens,
                        answer_characters=len(response.answer),
                        answer=response.answer if include_answers else None,
                        attempts=attempt.attempts,
                        retries=attempt.retries,
                        retry_delay_seconds=attempt.retry_delay_seconds,
                        retry_error_codes=attempt.retry_error_codes,
                        retry_error_statuses=attempt.retry_error_statuses,
                    )
                )
            except Exception as error:
                results.append(
                    _failed_request_result(
                        request_id=request_id,
                        prompt_id=prompt_id,
                        request_started=request_started,
                        measured_started=started,
                        error=error,
                        attempt=attempt,
                    )
                )

    effective_concurrency = min(concurrency, requests)
    await asyncio.gather(*(worker(index) for index in range(effective_concurrency)))
    duration = time.perf_counter() - started
    total_experiment_duration = time.perf_counter() - experiment_started

    results.sort(key=lambda result: result.request_id)
    successful = [result for result in results if result.success]
    failed = [result for result in results if not result.success]
    successful_latencies = [result.latency_seconds for result in successful]
    failed_latencies = [result.latency_seconds for result in failed]
    all_latencies = [result.latency_seconds for result in results]
    errors = Counter(result.error_type for result in results if not result.success)
    error_codes = Counter(
        str(result.error_code) for result in results if result.error_code is not None
    )
    error_statuses = Counter(
        result.error_status for result in results if result.error_status is not None
    )
    retried_error_codes = Counter(
        str(code)
        for result in results
        for code in result.retry_error_codes
        if code is not None
    )
    retried_error_statuses = Counter(
        status
        for result in results
        for status in result.retry_error_statuses
        if status is not None
    )
    input_tokens = sum(result.input_tokens for result in successful)
    output_tokens = sum(result.output_tokens for result in successful)
    thinking_tokens = sum(result.thinking_tokens for result in successful)
    generated_tokens = output_tokens + thinking_tokens
    failed_input_tokens = sum(result.input_tokens for result in failed)
    failed_output_tokens = sum(result.output_tokens for result in failed)
    failed_thinking_tokens = sum(result.thinking_tokens for result in failed)
    failed_generated_tokens = failed_output_tokens + failed_thinking_tokens
    successful_count = len(successful)

    return {
        "started_at": started_at,
        "measured_started_at": measured_started_at,
        "warmup": {
            "requested_requests": warmup_requests,
            "completed_requests": len(warmup_latencies),
            "failed_requests": 0,
            "duration_seconds": warmup_duration,
            "latency_seconds": latency_summary(warmup_latencies),
            "input_tokens": warmup_input_tokens,
            "output_tokens": warmup_output_tokens,
            "thinking_tokens": warmup_thinking_tokens,
            "generated_tokens": warmup_output_tokens + warmup_thinking_tokens,
            "attempts": warmup_attempts,
            "retries": warmup_retries,
            "retry_delay_seconds": warmup_retry_delay_seconds,
        },
        "configuration": {
            "requests": requests,
            "concurrency": concurrency,
            "effective_concurrency": effective_concurrency,
            "warmup_requests": warmup_requests,
            "workload_name": workload_name,
            "prompt_count": len(prompts),
            "temperature": temperature,
            "timeout_seconds": timeout_seconds,
            "project": project,
            "location": location,
            "model": model,
            "thinking_budget": thinking_budget,
            "max_output_tokens": max_output_tokens,
            "include_answers": include_answers,
            "max_retries": max_retries,
            "retry_base_delay_seconds": retry_base_delay_seconds,
            "retry_max_delay_seconds": retry_max_delay_seconds,
        },
        "summary": {
            "duration_seconds": duration,
            "total_experiment_duration_seconds": total_experiment_duration,
            "attempted_requests_per_second": requests / duration,
            "successful_requests_per_second": successful_count / duration,
            "successful_requests": successful_count,
            "failed_requests": len(failed),
            "success_rate": successful_count / requests,
            "latency_seconds": {
                "successful": latency_summary(successful_latencies),
                "failed": latency_summary(failed_latencies),
                "all_attempts": latency_summary(all_latencies),
            },
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thinking_tokens": thinking_tokens,
            "generated_tokens": generated_tokens,
            "failed_input_tokens": failed_input_tokens,
            "failed_output_tokens": failed_output_tokens,
            "failed_thinking_tokens": failed_thinking_tokens,
            "failed_generated_tokens": failed_generated_tokens,
            "input_tokens_per_second": input_tokens / duration,
            "output_tokens_per_second": output_tokens / duration,
            "thinking_tokens_per_second": thinking_tokens / duration,
            "generated_tokens_per_second": generated_tokens / duration,
            "average_input_tokens_per_success": (
                input_tokens / successful_count if successful_count else None
            ),
            "average_output_tokens_per_success": (
                output_tokens / successful_count if successful_count else None
            ),
            "average_thinking_tokens_per_success": (
                thinking_tokens / successful_count if successful_count else None
            ),
            "average_generated_tokens_per_success": (
                generated_tokens / successful_count if successful_count else None
            ),
            "total_experiment_input_tokens": (
                warmup_input_tokens + input_tokens + failed_input_tokens
            ),
            "total_experiment_output_tokens": (
                warmup_output_tokens + output_tokens + failed_output_tokens
            ),
            "total_experiment_thinking_tokens": (
                warmup_thinking_tokens + thinking_tokens + failed_thinking_tokens
            ),
            "total_experiment_generated_tokens": (
                warmup_output_tokens
                + warmup_thinking_tokens
                + output_tokens
                + thinking_tokens
                + failed_output_tokens
                + failed_thinking_tokens
            ),
            "attempts": sum(result.attempts for result in results),
            "retries": sum(result.retries for result in results),
            "requests_with_retries": sum(result.retries > 0 for result in results),
            "retry_delay_seconds": sum(
                result.retry_delay_seconds for result in results
            ),
            "errors": dict(errors),
            "error_codes": dict(error_codes),
            "error_statuses": dict(error_statuses),
            "retried_error_codes": dict(retried_error_codes),
            "retried_error_statuses": dict(retried_error_statuses),
        },
        "requests": [asdict(result) for result in results],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load test Gemini 2.5 Flash on Vertex AI"
    )
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--workload-name", default="short_answers")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--project")
    parser.add_argument("--location")
    parser.add_argument("--model")
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--include-answers", action="store_true")
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--retry-base-delay-seconds", type=float, default=0.5)
    parser.add_argument("--retry-max-delay-seconds", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


async def async_main() -> None:
    args = parse_args()
    project = args.project or os.getenv("GOOGLE_CLOUD_PROJECT")
    location = args.location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    model = args.model or os.getenv("GOOGLE_VERTEX_MODEL", "gemini-2.5-flash")
    provider = Gemini(
        project=project,
        location=location,
        model=model,
        thinking_budget=args.thinking_budget,
        max_output_tokens=args.max_output_tokens,
    )
    concurrency = (
        args.concurrency
        if args.concurrency is not None
        else provider.parallelism()
    )
    report = await run_load_test(
        provider,
        requests=args.requests,
        concurrency=concurrency,
        workload_name=args.workload_name,
        temperature=args.temperature,
        timeout_seconds=args.timeout_seconds,
        warmup_requests=args.warmup_requests,
        project=project,
        location=location,
        model=model,
        thinking_budget=args.thinking_budget,
        max_output_tokens=args.max_output_tokens,
        include_answers=args.include_answers,
        max_retries=args.max_retries,
        retry_base_delay_seconds=args.retry_base_delay_seconds,
        retry_max_delay_seconds=args.retry_max_delay_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    asyncio.run(async_main())
