import argparse
import asyncio
import json
import logging
import os
import statistics
import time
import warnings
from collections import Counter

from llm import Gemini
from prompts import PROMPTS

logging.getLogger("google_genai").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="google.auth._default")

SYSTEM_PROMPT = "You are a helpful assistant."

PADDING_SENTENCE = (
    "The following context describes brand tracking requirements for this "
    "category, including competitor sets, regional variations, and prior "
    "reporting periods. "
)


def padded_system_prompt(target_tokens):
    if not target_tokens:
        return SYSTEM_PROMPT
    filler = PADDING_SENTENCE * max(1, (target_tokens * 4) // len(PADDING_SENTENCE))
    return SYSTEM_PROMPT + "\n\n" + filler


def parse_args():
    p = argparse.ArgumentParser(
        description="Load-test the Gemini provider against the AEO prompt set. "
                    "Writes one JSON row per request to --out and prints a summary. "
                    "Does no retrying of its own; the provider owns that.",
        epilog="examples:\n"
               "  harness.py --count 1 --concurrency 1\n"
               "  harness.py --concurrency 100 --count 4000 --thinking 0\n"
               "  harness.py --concurrency 25 --seed 42 --tag seedtest\n"
               "  harness.py --concurrency 400 --count 2500 --input-padding 8000\n"
               "  harness.py --concurrency 100 --count 4000 --resume",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--concurrency", type=int, default=10, help="max requests in flight")
    p.add_argument("--count", type=int, default=len(PROMPTS), help="total requests (cycles prompts if > 100)")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="0 for reproducible benchmarks, 1.0 matches production")
    p.add_argument("--thinking", type=int, default=None,
                   help="thinking budget: 0 disables, -1 dynamic, omit for model default")
    p.add_argument("--seed", type=int, default=None, help="fixed sampler seed")
    p.add_argument("--input-padding", type=int, default=0,
                   help="pad the system prompt to roughly this many tokens, to stress TPM quota")
    p.add_argument("--resume", action="store_true",
                   help="skip requests already recorded in the output file and append")
    p.add_argument("--tag", default="", help="suffix for the output filename")
    p.add_argument("--out", default="results", help="directory for the JSONL log")
    return p.parse_args()


async def one_request(provider, semaphore, index, prompt, temperature, t0, system_prompt, sink):
    async with semaphore:
        started = time.perf_counter()
        offset = started - t0
        try:
            response = await provider.ask_generic_question(system_prompt, prompt, temperature)
            return sink({
                "index": index,
                "prompt": prompt,
                "ok": True,
                "start_offset": offset,
                "latency": time.perf_counter() - started,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "answer_tokens": response.answer_tokens,
                "thinking_tokens": response.thinking_tokens,
                "finish_reason": response.finish_reason,
                "retries": response.retries,
                "answer_chars": len(response.answer or ""),
                "answer_is_none": response.answer is None,
                "answer": response.answer,
            })
        except Exception as error:
            return sink({
                "index": index,
                "prompt": prompt,
                "ok": False,
                "start_offset": offset,
                "latency": time.perf_counter() - started,
                "error_type": type(error).__name__,
                "error_code": getattr(error, "code", None),
                "error": str(error)[:300],
            })


def already_done(path):
    done = {}
    if not os.path.exists(path):
        return done
    with open(path) as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row["index"]] = row
    return done


async def run(args, path):
    provider = Gemini(thinking_budget=args.thinking, seed=args.seed)
    semaphore = asyncio.Semaphore(args.concurrency)
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.count)]
    system_prompt = padded_system_prompt(args.input_padding)

    done = already_done(path) if args.resume else {}
    todo = [(i, p) for i, p in enumerate(prompts) if i not in done]
    if args.resume:
        print(f"resuming: {len(done)} already recorded, {len(todo)} to go")

    thinking = "model default" if args.thinking is None else args.thinking
    print(f"{args.count} requests at concurrency {args.concurrency}, "
          f"temperature {args.temperature}, thinking budget {thinking}"
          + (f", system prompt padded to ~{args.input_padding} tokens" if args.input_padding else ""))

    with open(path, "a" if args.resume else "w") as handle:
        def sink(row):
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            return row

        wall_start = time.perf_counter()
        rows = await asyncio.gather(*[
            one_request(provider, semaphore, i, prompt, args.temperature,
                        wall_start, system_prompt, sink)
            for i, prompt in todo
        ], return_exceptions=True)
        wall = time.perf_counter() - wall_start

    crashed = [r for r in rows if not isinstance(r, dict)]
    for error in crashed:
        print(f"harness bug, request row lost: {type(error).__name__}: {error}")

    rows = [r for r in rows if isinstance(r, dict)] + list(done.values())
    return rows, wall


def summarize(rows, wall, args):
    ok = [r for r in rows if r["ok"]]
    failed = [r for r in rows if not r["ok"]]
    latencies = sorted(r["latency"] for r in ok)

    def pct(p):
        if not latencies:
            return float("nan")
        return latencies[min(int(len(latencies) * p / 100), len(latencies) - 1)]

    print(f"\n--- results ---")
    print(f"wall clock      {wall:.1f}s")
    print(f"succeeded       {len(ok)}/{len(rows)}")
    print(f"failed          {len(failed)}")
    print(f"throughput      {len(ok) / wall:.2f} req/s")

    if latencies:
        print(f"\nlatency (successful requests)")
        print(f"  min           {latencies[0]:.2f}s")
        print(f"  p50           {pct(50):.2f}s")
        print(f"  p95           {pct(95):.2f}s")
        print(f"  p99           {pct(99):.2f}s")
        print(f"  max           {latencies[-1]:.2f}s")
        print(f"  mean          {statistics.mean(latencies):.2f}s")

        inputs = [r["input_tokens"] for r in ok]
        outputs = [r["output_tokens"] for r in ok]
        answers = [r["answer_tokens"] for r in ok]
        thoughts = [r["thinking_tokens"] for r in ok]
        print(f"\ntokens (billed output = answer + thinking)")
        print(f"  input total   {sum(inputs)}  (mean {statistics.mean(inputs):.0f})")
        print(f"  output total  {sum(outputs)}")
        print(f"    answer      {sum(answers)}  (mean {statistics.mean(answers):.0f})")
        print(f"    thinking    {sum(thoughts)}  (mean {statistics.mean(thoughts):.0f}, "
              f"{100 * sum(thoughts) / sum(outputs):.0f}% of output)")
        print(f"  output mean   {statistics.mean(outputs):.0f}")
        print(f"  output range  {min(outputs)} - {max(outputs)}")
        tpm = (sum(inputs) + sum(outputs)) / wall * 60
        print(f"  tokens/min    {tpm:,.0f}  (input {sum(inputs)/wall*60:,.0f} + output {sum(outputs)/wall*60:,.0f})")

        retried = [r for r in ok if r.get("retries")]
        if retried:
            print(f"\nretries         {len(retried)} of {len(ok)} succeeded only after a retry "
                  f"({Counter(r['retries'] for r in retried).most_common()})")

        reasons = Counter(r["finish_reason"] for r in ok)
        if set(reasons) != {"FinishReason.STOP"}:
            print(f"\nfinish reasons  {dict(reasons)}")

        empty = [r for r in ok if r["answer_is_none"] or r["answer_chars"] == 0]
        if empty:
            print(f"\n  WARNING: {len(empty)} successful responses had no answer text")

    if failed:
        print(f"\nerrors")
        for (etype, code), n in Counter((r["error_type"], r["error_code"]) for r in failed).most_common():
            print(f"  {n:4d}  {etype}" + (f" (code {code})" if code else ""))
        print(f"\n  first error: {failed[0]['error']}")


def main():
    args = parse_args()

    os.makedirs(args.out, exist_ok=True)
    name = f"c{args.concurrency}_n{args.count}" + (f"_{args.tag}" if args.tag else "")
    path = os.path.join(args.out, name + ".jsonl")

    rows, wall = asyncio.run(run(args, path))

    summarize(rows, wall, args)
    print(f"\nper-request rows written to {path}")


if __name__ == "__main__":
    main()
