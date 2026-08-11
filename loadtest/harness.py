"""Open-loop step-ramp load harness for LLM providers.

Not part of the provider library — this is an experiment tool. It fires
requests at a fixed arrival rate per step (open-loop: arrivals do not wait
for responses), holding each step for a fixed duration, and stops the ramp
when a step's error rate exceeds --stop-error-rate.

Per-request records are written as JSONL for offline analysis; a per-step
summary is printed at the end of each step.

Run from the repo root:
    GOOGLE_CLOUD_PROJECT=evertune-tests .venv/bin/python -m loadtest.harness \
        --steps 1,2,5,10 --step-duration 60 --output results/baseline.jsonl
"""
import argparse
import asyncio
import json
import os
import random
import re
import time

from llm import Gemini

SYSTEM_PROMPT = (
    "You are a helpful shopping assistant. Give concise, trustworthy product "
    "recommendations with brief reasoning, the way a search engine's AI "
    "overview would."
)

# Same intent, varied phrasing: realistic spread and avoids any prompt-cache
# effects (moot at this prompt size, but good hygiene).
QUESTIONS = [
    "I'm looking to buy a robot vacuum. What do you recommend?",
    "What's the best robot vacuum for a home with pets?",
    "Which robot vacuum should I buy for under $400?",
    "What robot vacuum is best for thick carpet?",
    "Recommend a robot vacuum that handles pet hair well.",
    "What's a good robot vacuum for hardwood floors?",
    "Which robot vacuum has the best obstacle avoidance?",
    "What robot vacuum should I get for a two-story house?",
    "Recommend a dual robot vacuum/mop, that can empty its own dustbin, and has object avoidance technology",
    "What's the most reliable robot vacuum brand right now?",
]

# Cheap on-task/quality proxy: does the answer name real robot-vacuum brands?
BRAND_PATTERN = re.compile(
    r"\b(roomba|irobot|roborock|ecovacs|deebot|shark|eufy|dreame|narwal|dyson|bissell)\b",
    re.IGNORECASE,
)

# Gemini 2.5 Flash on Vertex, published per-token pricing (USD per 1M tokens).
COST_PER_M_INPUT = 0.30
COST_PER_M_OUTPUT = 2.50

REQUEST_TIMEOUT_S = 120.0


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, int(p / 100 * len(sorted_values)))
    return sorted_values[idx]


def classify_error(exc):
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if code == 429:
        return "429"
    if isinstance(code, int) and 500 <= code < 600:
        return "5xx"
    return f"other:{type(exc).__name__}"


async def loop_lag_monitor(stop_event, lag_samples, interval=0.01):
    """Measures event-loop scheduling delay — proof the harness isn't the bottleneck."""
    while not stop_event.is_set():
        start = time.perf_counter()
        await asyncio.sleep(interval)
        lag_samples.append(time.perf_counter() - start - interval)


async def one_request(llm, semaphore, step_rps, question, timeout_s, temperature=1.0, save_answer=False):
    record = {
        "step_rps": step_rps,
        "question": question,
        "temperature": temperature,
        "started": time.time(),
    }
    async with semaphore:
        try:
            response = await asyncio.wait_for(
                llm.ask_generic_question(SYSTEM_PROMPT, question, temperature=temperature),
                timeout=timeout_s,
            )
            record.update(
                latency_s=time.time() - record["started"],
                ok=True,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                answer_chars=len(response.answer),
                brands=sorted(set(m.lower() for m in BRAND_PATTERN.findall(response.answer))),
            )
            if save_answer:
                record["answer"] = response.answer
        except Exception as exc:  # noqa: BLE001 — we want every failure classified, not raised
            record.update(
                latency_s=time.time() - record["started"],
                ok=False,
                error=classify_error(exc),
                error_detail=str(exc)[:300],
            )
    return record


async def run_step(rps, duration_s, make_task):
    """Fire `rps` paced arrivals for `duration_s`, open-loop.

    `make_task` is a no-arg callable returning a coroutine for one request;
    it owns question choice, semaphore, and record shape.
    """
    records = []
    tasks = []
    step_start = time.perf_counter()
    interval = 1.0 / rps
    arrivals = int(rps * duration_s)
    for i in range(arrivals):
        # Paced, jittered-uniform arrivals: avoids second-level bursts, which
        # Google documents as a throttling trigger even under per-minute limits.
        target = step_start + i * interval + random.uniform(-0.5, 0.5) * interval
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(make_task()))
    for task in tasks:
        records.append(await task)
    return records


def summarize_step(rps, records):
    ok = [r for r in records if r["ok"]]
    errors = [r for r in records if not r["ok"]]
    error_rate = len(errors) / len(records) if records else 0.0
    latencies = sorted(r["latency_s"] for r in ok)
    error_counts = {}
    for r in errors:
        error_counts[r["error"]] = error_counts.get(r["error"], 0) + 1
    total_in = sum(r["input_tokens"] for r in ok)
    total_out = sum(r["output_tokens"] for r in ok)
    cost = (total_in * COST_PER_M_INPUT + total_out * COST_PER_M_OUTPUT) / 1e6
    summary = {
        "step_rps": rps,
        "requests": len(records),
        "ok": len(ok),
        "error_rate": round(error_rate, 4),
        "errors": error_counts,
        "latency_p50_s": round(percentile(latencies, 50) or 0, 3),
        "latency_p95_s": round(percentile(latencies, 95) or 0, 3),
        "latency_p99_s": round(percentile(latencies, 99) or 0, 3),
        "avg_input_tokens": round(total_in / len(ok), 1) if ok else 0,
        "avg_output_tokens": round(total_out / len(ok), 1) if ok else 0,
        "step_cost_usd": round(cost, 4),
        "answers_with_brand_pct": round(100 * sum(1 for r in ok if r["brands"]) / len(ok), 1) if ok else 0,
    }
    return summary


async def run(args):
    llm = Gemini()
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
                lambda: one_request(llm, semaphore, rps, random.choice(QUESTIONS),
                                    REQUEST_TIMEOUT_S, args.temperature, args.save_answers),
            )
            for record in records:
                out.write(json.dumps(record) + "\n")
            out.flush()
            summary = summarize_step(rps, records)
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
        print(f"event-loop lag: max {max(lag_samples)*1000:.1f}ms "
              f"(harness health: <50ms means the client was not the bottleneck)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=lambda s: [float(x) for x in s.split(",")],
                        default=[1, 2, 5, 10])
    parser.add_argument("--step-duration", type=float, default=60.0)
    parser.add_argument("--stop-error-rate", type=float, default=0.05)
    parser.add_argument("--stop-latency-factor", type=float, default=5.0,
                        help="stop the ramp if a step's p99 exceeds this multiple of the first step's p99")
    parser.add_argument("--max-in-flight", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--save-answers", action="store_true",
                        help="include full answer text in each JSONL record (for quality analysis)")
    parser.add_argument("--output", default="results/run.jsonl")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
