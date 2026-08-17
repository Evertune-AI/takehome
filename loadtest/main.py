import argparse
import asyncio
import json
import sys
import time

from llm import Gemini
from loadtest.prompts import build_prompt_pool
from loadtest.runner import run_steady_state, run_ramp
from loadtest.report import summarize, print_summary, print_ramp_table


async def cmd_steady(args):
    llm = Gemini()
    pool = build_prompt_pool()
    print(f"Running steady-state: concurrency={args.concurrency}, "
          f"requests={args.requests}, model={getattr(llm, '_model', 'gemini-2.5-flash')}")

    result = await run_steady_state(llm, pool, args.concurrency, args.requests, args.temperature)
    summary = summarize(result, label=f"steady concurrency={args.concurrency}")
    print_summary(summary)

    if args.out:
        _write_json(args.out, {"mode": "steady", "config": vars(args), "summary": summary})


async def cmd_ramp(args):
    llm = Gemini()
    pool = build_prompt_pool()
    print(f"Running ramp: {args.start} -> {args.max} step {args.step}, "
          f"{args.requests_per_step} requests/step")

    by_step = await run_ramp(
        llm, pool, args.start, args.max, args.step, args.requests_per_step, args.temperature
    )
    summaries_by_step = {c: summarize(r, label=f"concurrency={c}") for c, r in by_step.items()}
    for summary in summaries_by_step.values():
        print_summary(summary)
    print_ramp_table(by_step, summaries_by_step)

    if args.out:
        _write_json(args.out, {
            "mode": "ramp",
            "config": vars(args),
            "summaries_by_concurrency": summaries_by_step,
        })


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\nWrote results to {path}")


def main():
    parser = argparse.ArgumentParser(description="Gemini Vertex load test")
    sub = parser.add_subparsers(dest="mode", required=True)

    steady = sub.add_parser("steady", help="Fixed concurrency, sustained load")
    steady.add_argument("--concurrency", type=int, default=30)
    steady.add_argument("--requests", type=int, default=150)
    steady.add_argument("--temperature", type=float, default=0.7)
    steady.add_argument("--out", type=str, default=None, help="Write JSON results to this path")
    steady.set_defaults(func=cmd_steady)

    ramp = sub.add_parser("ramp", help="Step concurrency up to find the breaking point")
    ramp.add_argument("--start", type=int, default=10)
    ramp.add_argument("--max", type=int, default=100)
    ramp.add_argument("--step", type=int, default=10)
    ramp.add_argument("--requests-per-step", type=int, default=40)
    ramp.add_argument("--temperature", type=float, default=0.7)
    ramp.add_argument("--out", type=str, default=None, help="Write JSON results to this path")
    ramp.set_defaults(func=cmd_ramp)

    args = parser.parse_args()
    asyncio.run(args.func(args))


if __name__ == "__main__":
    main()
