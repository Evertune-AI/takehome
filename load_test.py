"""
Load testing harness for Gemini 2.5 Flash on Vertex AI.

Runs concurrent requests at increasing parallelism levels to characterize:
- Latency (p50, p90, p99)
- Throughput (requests/sec, tokens/sec)
- Error rate and failure modes
- Concurrency headroom

Usage:
    python load_test.py [--levels 10,25,50,100] [--requests-per-level 50] [--prompt-size small|medium|large]
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field

from llm import LLM
from llm.gemini import Gemini

PROMPTS = {
    "small": {
        "system": "You are a helpful assistant. Reply in one sentence.",
        "question": "What is the capital of France?",
    },
    "medium": {
        "system": (
            "You are a knowledgeable science educator. Provide clear, accurate "
            "explanations at an undergraduate level. Include relevant examples."
        ),
        "question": (
            "Explain how CRISPR-Cas9 gene editing works, including the mechanism "
            "of action, current applications in medicine, and ethical considerations."
        ),
    },
    "large": {
        "system": (
            "You are a senior software architect writing detailed technical documentation. "
            "Be thorough, precise, and include code examples where relevant. "
            "Structure your response with clear sections and subsections."
        ),
        "question": (
            "Design a distributed rate limiter for a multi-region API gateway. "
            "Cover the data structures, consistency model, failover strategy, "
            "and provide pseudocode for the core algorithm. Discuss the tradeoffs "
            "between sliding window, token bucket, and leaky bucket approaches. "
            "Include considerations for hot partitions and clock skew."
        ),
    },
}


@dataclass
class RequestResult:
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    success: bool = True


@dataclass
class LevelReport:
    concurrency: int
    total_requests: int
    successful: int
    failed: int
    error_rate: float
    duration_s: float
    throughput_rps: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p99_ms: float
    latency_min_ms: float
    latency_max_ms: float
    latency_mean_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    tokens_per_sec: float
    errors: dict = field(default_factory=dict)


async def run_single_request(
    llm: LLM, system_prompt: str, question: str, temperature: float
) -> RequestResult:
    start = time.perf_counter()
    try:
        response = await llm.ask_generic_question(system_prompt, question, temperature)
        elapsed = (time.perf_counter() - start) * 1000
        return RequestResult(
            latency_ms=elapsed,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        error_type = type(e).__name__
        error_msg = str(e)[:200]
        return RequestResult(
            latency_ms=elapsed,
            error=f"{error_type}: {error_msg}",
            success=False,
        )


async def run_level(
    llm: LLM,
    concurrency: int,
    total_requests: int,
    system_prompt: str,
    question: str,
    temperature: float,
) -> LevelReport:
    semaphore = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def bounded_request():
        async with semaphore:
            return await run_single_request(llm, system_prompt, question, temperature)

    wall_start = time.perf_counter()
    tasks = [asyncio.create_task(bounded_request()) for _ in range(total_requests)]
    results = await asyncio.gather(*tasks)
    wall_elapsed = time.perf_counter() - wall_start

    successes = [r for r in results if r.success]
    failures = [r for r in results if not r.success]

    # Categorize errors
    error_counts: dict[str, int] = {}
    for r in failures:
        key = r.error.split(":")[0] if r.error else "Unknown"
        error_counts[key] = error_counts.get(key, 0) + 1

    latencies = [r.latency_ms for r in successes] if successes else [0]
    latencies.sort()

    def percentile(data, p):
        k = (len(data) - 1) * (p / 100)
        f = int(k)
        c = f + 1
        if c >= len(data):
            return data[f]
        return data[f] + (k - f) * (data[c] - data[f])

    total_tokens = sum(r.input_tokens + r.output_tokens for r in successes)

    return LevelReport(
        concurrency=concurrency,
        total_requests=total_requests,
        successful=len(successes),
        failed=len(failures),
        error_rate=len(failures) / total_requests * 100,
        duration_s=wall_elapsed,
        throughput_rps=len(successes) / wall_elapsed if wall_elapsed > 0 else 0,
        latency_p50_ms=percentile(latencies, 50),
        latency_p90_ms=percentile(latencies, 90),
        latency_p99_ms=percentile(latencies, 99),
        latency_min_ms=latencies[0],
        latency_max_ms=latencies[-1],
        latency_mean_ms=statistics.mean(latencies),
        avg_input_tokens=statistics.mean([r.input_tokens for r in successes]) if successes else 0,
        avg_output_tokens=statistics.mean([r.output_tokens for r in successes]) if successes else 0,
        tokens_per_sec=total_tokens / wall_elapsed if wall_elapsed > 0 else 0,
        errors=error_counts,
    )


def print_report(report: LevelReport):
    print(f"\n{'='*70}")
    print(f"  Concurrency: {report.concurrency}  |  Requests: {report.total_requests}")
    print(f"{'='*70}")
    print(f"  Duration:       {report.duration_s:8.1f}s")
    print(f"  Successful:     {report.successful:>8d}  |  Failed: {report.failed}")
    print(f"  Error rate:     {report.error_rate:8.1f}%")
    print(f"  Throughput:     {report.throughput_rps:8.2f} req/s")
    print(f"  Tokens/sec:     {report.tokens_per_sec:8.1f}")
    print(f"  ---")
    print(f"  Latency (ms):")
    print(f"    min:          {report.latency_min_ms:8.0f}")
    print(f"    p50:          {report.latency_p50_ms:8.0f}")
    print(f"    p90:          {report.latency_p90_ms:8.0f}")
    print(f"    p99:          {report.latency_p99_ms:8.0f}")
    print(f"    max:          {report.latency_max_ms:8.0f}")
    print(f"    mean:         {report.latency_mean_ms:8.0f}")
    print(f"  ---")
    print(f"  Avg tokens:     in={report.avg_input_tokens:.0f}  out={report.avg_output_tokens:.0f}")
    if report.errors:
        print(f"  Errors:")
        for err_type, count in sorted(report.errors.items(), key=lambda x: -x[1]):
            print(f"    {err_type}: {count}")


async def main():
    parser = argparse.ArgumentParser(description="Load test Gemini 2.5 Flash on Vertex AI")
    parser.add_argument(
        "--levels",
        default="1,5,10,25,50",
        help="Comma-separated concurrency levels (default: 1,5,10,25,50)",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=30,
        help="Total requests per concurrency level (default: 30)",
    )
    parser.add_argument(
        "--prompt-size",
        choices=["small", "medium", "large"],
        default="small",
        help="Prompt complexity (default: small)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature (default: 0.0)",
    )
    parser.add_argument(
        "--output-json",
        help="Write results to JSON file",
    )
    args = parser.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    prompt = PROMPTS[args.prompt_size]

    print(f"Load Test: Gemini 2.5 Flash on Vertex AI")
    print(f"Prompt size: {args.prompt_size}")
    print(f"Concurrency levels: {levels}")
    print(f"Requests per level: {args.requests_per_level}")
    print(f"Temperature: {args.temperature}")

    llm = Gemini()
    reports = []

    for level in levels:
        print(f"\n>>> Starting level: concurrency={level} ...")
        report = await run_level(
            llm,
            concurrency=level,
            total_requests=args.requests_per_level,
            system_prompt=prompt["system"],
            question=prompt["question"],
            temperature=args.temperature,
        )
        reports.append(report)
        print_report(report)

        # Brief cooldown between levels to avoid quota compounding
        if level != levels[-1]:
            print(f"\n  (cooling down 5s before next level...)")
            await asyncio.sleep(5)

    # Summary table
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Conc':>5} | {'RPS':>7} | {'p50ms':>7} | {'p90ms':>7} | {'p99ms':>7} | {'Err%':>6} | {'Tok/s':>7}")
    print(f"  {'-'*5}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*7}")
    for r in reports:
        print(
            f"  {r.concurrency:5d} | {r.throughput_rps:7.2f} | {r.latency_p50_ms:7.0f} | "
            f"{r.latency_p90_ms:7.0f} | {r.latency_p99_ms:7.0f} | {r.error_rate:5.1f}% | "
            f"{r.tokens_per_sec:7.0f}"
        )

    if args.output_json:
        json_data = []
        for r in reports:
            d = {
                "concurrency": r.concurrency,
                "total_requests": r.total_requests,
                "successful": r.successful,
                "failed": r.failed,
                "error_rate_pct": r.error_rate,
                "duration_s": round(r.duration_s, 2),
                "throughput_rps": round(r.throughput_rps, 2),
                "latency_p50_ms": round(r.latency_p50_ms, 0),
                "latency_p90_ms": round(r.latency_p90_ms, 0),
                "latency_p99_ms": round(r.latency_p99_ms, 0),
                "latency_min_ms": round(r.latency_min_ms, 0),
                "latency_max_ms": round(r.latency_max_ms, 0),
                "latency_mean_ms": round(r.latency_mean_ms, 0),
                "avg_input_tokens": round(r.avg_input_tokens, 0),
                "avg_output_tokens": round(r.avg_output_tokens, 0),
                "tokens_per_sec": round(r.tokens_per_sec, 0),
                "errors": r.errors,
            }
            json_data.append(d)
        with open(args.output_json, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"\n  Results written to {args.output_json}")


if __name__ == "__main__":
    asyncio.run(main())
