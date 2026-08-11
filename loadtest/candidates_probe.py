"""Probe: does candidate_count > 1 buy throughput per request?

Hypothesis under test: the rate wall we hit is token-denominated (TPM), not
request-denominated (RPM). If so, packing k candidates per request does NOT
raise total answers/sec — the token budget is consumed either way — but it
cuts request count by k, which may behave differently against shared
capacity. If the wall were RPM-based, candidates would multiply throughput.

Uses the genai SDK directly rather than the Gemini provider, because
LLM.SimpleResponse carries a single answer by design — multi-candidate
support is an open interface question, not something to smuggle in.

Run from the repo root:
    GOOGLE_CLOUD_PROJECT=evertune-tests .venv/bin/python -m loadtest.candidates_probe \
        --candidates 5 --steps 10,15,25 --output results/candidates.jsonl
"""
import argparse
import asyncio
import json
import os
import random
import time

import httpx
from google import genai
from google.genai import types

from loadtest.harness import (
    SYSTEM_PROMPT,
    QUESTIONS,
    BRAND_PATTERN,
    REQUEST_TIMEOUT_S,
    classify_error,
    loop_lag_monitor,
    percentile,
    run_step,
)

COST_PER_M_INPUT = 0.30
COST_PER_M_OUTPUT = 2.50


async def one_request(client, model, semaphore, step_rps, candidate_count):
    record = {
        "step_rps": step_rps,
        "candidate_count": candidate_count,
        "started": time.time(),
    }
    async with semaphore:
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=random.choice(QUESTIONS),
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=1.0,
                        candidate_count=candidate_count,
                    ),
                ),
                timeout=REQUEST_TIMEOUT_S,
            )
            answers = []
            for candidate in response.candidates or []:
                if candidate.content and candidate.content.parts:
                    text = "".join(
                        part.text or ""
                        for part in candidate.content.parts
                        if not getattr(part, "thought", False)
                    )
                    if text:
                        answers.append(text)
            record.update(
                latency_s=time.time() - record["started"],
                ok=True,
                candidates_returned=len(answers),
                input_tokens=response.usage_metadata.prompt_token_count,
                output_tokens=(response.usage_metadata.total_token_count
                               - response.usage_metadata.prompt_token_count),
                answers_with_brands=sum(1 for a in answers if BRAND_PATTERN.search(a)),
            )
        except Exception as exc:  # noqa: BLE001
            record.update(
                latency_s=time.time() - record["started"],
                ok=False,
                error=classify_error(exc),
                error_detail=str(exc)[:300],
            )
    return record


def summarize_step(rps, candidate_count, records):
    ok = [r for r in records if r["ok"]]
    errors = [r for r in records if not r["ok"]]
    latencies = sorted(r["latency_s"] for r in ok)
    error_counts = {}
    for r in errors:
        error_counts[r["error"]] = error_counts.get(r["error"], 0) + 1
    total_in = sum(r["input_tokens"] for r in ok)
    total_out = sum(r["output_tokens"] for r in ok)
    answers = sum(r["candidates_returned"] for r in ok)
    cost = (total_in * COST_PER_M_INPUT + total_out * COST_PER_M_OUTPUT) / 1e6
    return {
        "step_rps": rps,
        "candidate_count": candidate_count,
        "requests": len(records),
        "ok": len(ok),
        "error_rate": round(len(errors) / len(records), 4) if records else 0,
        "errors": error_counts,
        "answers_returned": answers,
        "avg_candidates_per_ok_request": round(answers / len(ok), 2) if ok else 0,
        "latency_p50_s": round(percentile(latencies, 50) or 0, 3),
        "latency_p95_s": round(percentile(latencies, 95) or 0, 3),
        "latency_p99_s": round(percentile(latencies, 99) or 0, 3),
        "avg_output_tokens_per_request": round(total_out / len(ok), 1) if ok else 0,
        "cost_per_1k_answers_usd": round(1000 * cost / answers, 4) if answers else 0,
    }


async def run(args):
    client = genai.Client(
        vertexai=True,
        project=os.getenv("GOOGLE_CLOUD_PROJECT"),
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(
                limits=httpx.Limits(max_connections=2500, max_keepalive_connections=2500),
                timeout=httpx.Timeout(REQUEST_TIMEOUT_S),
            ),
        ),
    )
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    semaphore = asyncio.Semaphore(args.max_in_flight)
    stop_event = asyncio.Event()
    lag_samples = []
    monitor = asyncio.create_task(loop_lag_monitor(stop_event, lag_samples))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as out:
        baseline_p99 = None
        for rps in args.steps:
            records = await run_step(
                rps, args.step_duration,
                lambda: one_request(client, model, semaphore, rps, args.candidates),
            )
            for record in records:
                out.write(json.dumps(record) + "\n")
            out.flush()
            summary = summarize_step(rps, args.candidates, records)
            print(json.dumps(summary, indent=2))
            if baseline_p99 is None:
                baseline_p99 = summary["latency_p99_s"]
            if summary["error_rate"] > args.stop_error_rate:
                print(f"Stopping ramp: error rate {summary['error_rate']:.1%} exceeds "
                      f"{args.stop_error_rate:.0%} at {rps} rps.")
                break
            if summary["latency_p99_s"] > args.stop_latency_factor * baseline_p99:
                print(f"Stopping ramp: p99 latency {summary['latency_p99_s']}s exceeds "
                      f"{args.stop_latency_factor}x baseline ({baseline_p99}s) at {rps} rps.")
                break

    stop_event.set()
    await monitor
    if lag_samples:
        print(f"event-loop lag: max {max(lag_samples)*1000:.1f}ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--steps", type=lambda s: [float(x) for x in s.split(",")],
                        default=[10, 15, 25])
    parser.add_argument("--step-duration", type=float, default=60.0)
    parser.add_argument("--stop-error-rate", type=float, default=0.05)
    parser.add_argument("--stop-latency-factor", type=float, default=5.0,
                        help="stop the ramp if a step's p99 exceeds this multiple of the first step's p99")
    parser.add_argument("--max-in-flight", type=int, default=2500)
    parser.add_argument("--output", default="results/candidates.jsonl")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
