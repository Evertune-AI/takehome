"""Production driver: issue a real batch of prompts and record every result.

This is the layer that legitimately knows about both ``config`` and ``engine``
-- it builds the second from the first. Everything below it is unaware of how
it was configured, which is what keeps the dependency running one way.

The calibration driver, when it exists, differs from this file in two places
only: where the work comes from, and what it reports afterwards. It uses the
same executor, provider, regulator and retry policy, because a load test
against a separate code path measures something we do not ship.

    # See what a run would do, and what it would cost. Issues nothing.
    python pipeline_run.py --work workloads/geo_sample.json

    # Actually issue it.
    python pipeline_run.py --work workloads/geo_sample.json --confirm

A workload carries its own configuration, so one file fully describes an
experiment and there is no second file to remember. CLI flags still override
it, for sweeping a single dimension without editing the workload.

Dry-run is the default deliberately. Every request costs money and the cheapest
way to discover a misconfigured batch is before it is issued rather than from
the bill.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any, Iterator

from config.descriptor import RunDescriptor, new_batch_id
from config.schema import RunConfig
from config.workload import Workload
from engine.executor import ExecutionProgress, Executor
from engine.ledger import RunLedger, completed_item_ids
from engine.regulator import FixedRegulator, OpenRegulator
from engine.telemetry import TELEMETRY_FILENAME, HostTelemetry
from engine.work import WorkItem
from llm.gemini import Gemini

#: Indicative Vertex list prices per million tokens, for the dry-run estimate
#: only. **Unverified against an invoice** -- confirm before quoting a cost to
#: anyone. Nothing downstream depends on these: the ledger stores token counts
#: and cost is derived at analysis time, so a wrong rate here is a wrong
#: estimate, never a wrong record.
PRICE_PER_MTOK_INPUT = 0.30
PRICE_PER_MTOK_OUTPUT = 2.50

#: Measured in DESIGN.md 2.4: 168 visible + 699 reasoning for a ranking.
#: Used only to size the dry-run estimate before anything has been observed.
ASSUMED_BILLED_OUTPUT_TOKENS = 867
ASSUMED_INPUT_TOKENS = 30


def estimate(items: list[WorkItem], skipped: int) -> dict[str, Any]:
    """What the run would issue and roughly what it would cost."""
    pending = len(items) - skipped
    output_tokens = pending * ASSUMED_BILLED_OUTPUT_TOKENS
    input_tokens = pending * ASSUMED_INPUT_TOKENS
    return {
        "pending": pending,
        "input_tokens": input_tokens,
        "billed_output_tokens": output_tokens,
        "usd": (
            input_tokens / 1e6 * PRICE_PER_MTOK_INPUT
            + output_tokens / 1e6 * PRICE_PER_MTOK_OUTPUT
        ),
    }


def build_regulator(config: RunConfig) -> FixedRegulator:
    """Seed the regulator's projections from the configured profiles.

    Seeded, not fixed: the rolling p95 takes over once there is evidence. That
    matters more than it sounds, because measurement showed billed output is
    dominated by reasoning, whose length depends on how hard the model finds
    the question rather than on the answer length we configured.
    """
    projections = {
        name: profile.to_profile(name).projected_output_tokens
        + max(0, profile.thinking_budget or 0)
        for name, profile in config.profiles.items()
    }
    return FixedRegulator(config.regulator.to_budget(), projections=projections)


def print_progress(progress: ExecutionProgress) -> None:
    done = dict(progress.dispositions)
    complete = done.get("complete", 0)
    others = {k: v for k, v in done.items() if k != "complete"}
    suffix = f"  {others}" if others else ""
    print(
        f"  {progress.attempted}/{progress.total}  complete={complete}{suffix}",
        flush=True,
    )


async def run(args: argparse.Namespace) -> int:
    workload = Workload.load(args.work, limit=args.limit, overrides=_overrides(args))
    config = workload.config
    items = workload.items

    # Mirrors the workload's own sub-path, so results/ has the same shape as
    # workloads/ and two variants of one sweep cannot collide.
    run_dir = workload.results_dir(args.run)
    already_done = completed_item_ids(run_dir) if config.resume else set()
    skipped = sum(1 for item in items if item.item_id in already_done)
    plan = estimate(items, skipped)

    print(f"workload    {workload.path}  ({len(items)} requests)")
    if workload.description:
        print(f"            {workload.description}")
    print(f"results     {run_dir}")
    print(f"resume      {config.resume}  (skipping {skipped} already complete)")
    print(f"provider    {config.provider.model} @ {config.provider.location}")
    print(f"workers     {config.workers}   pool {config.provider.max_concurrent}")
    print(
        f"budget      {config.regulator.token_budget_per_min:,} output tokens/min, "
        f"max {config.regulator.max_concurrent} in flight"
    )
    ledger_cfg = config.ledger
    modes = [n for n, on in (("observations", ledger_cfg.observations),
                             ("responses", ledger_cfg.responses)) if on]
    print(f"persisting  {', '.join(modes) if modes else 'nothing'}")
    if not ledger_cfg.observations:
        # Resume reads observations. Without them a rerun reissues everything
        # and pays for it again -- a money bug, so it must be impossible to miss.
        print(
            "            WARNING: observations disabled, so this run cannot be "
            "resumed.\n"
            "                     A rerun will reissue every request and pay again."
        )
    print(
        f"estimate    {plan['pending']} requests, "
        f"~{plan['billed_output_tokens']:,} billed output tokens, "
        f"~${plan['usd']:.2f} (rates unverified)"
    )

    for warning in config.warnings():
        print(f"\nWARNING     {warning}")

    if not args.confirm:
        print("\ndry run: nothing issued. Re-run with --confirm to spend quota.")
        return 0
    if plan["pending"] == 0:
        print("\nnothing to do: every item is already complete.")
        return 0

    print("\nauthenticating...", flush=True)
    provider = await Gemini.create(
        project=config.provider.project,
        location=config.provider.location,
        model=config.provider.model,
        max_concurrent=config.provider.max_concurrent,
        max_keepalive=config.provider.max_keepalive,
        timeout_s=config.provider.timeout_s,
        retry_policy=config.retry.to_policy(),
    )
    print("  " + provider.preflight_report.summary().replace("\n", "\n  "), flush=True)

    batch_id = new_batch_id()
    descriptor = RunDescriptor.create(config, batch_id=batch_id)
    descriptor.preflight = {
        "credentials_ms": provider.preflight_report.credentials_ms,
        "refresh_ms": provider.preflight_report.refresh_ms,
        "probe_ms": provider.preflight_report.probe_ms,
    }
    descriptor.items_total = len(items)
    # Written before anything is issued, so a run killed halfway still says
    # what produced its records.
    descriptor.write(run_dir)

    regulator = build_regulator(config)

    print(f"\nrunning  batch_id={batch_id}", flush=True)
    async with RunLedger(
        run_dir,
        lane_id=0,
        observations=config.ledger.observations,
        responses=config.ledger.responses,
        queue_size=config.ledger.queue_size,
        batch_max=config.ledger.batch_max,
    ) as ledger:
        # Sampling runs on its own thread and writes the CSV there, so the
        # time series costs the request path nothing -- and keeps sampling
        # when the event loop is saturated, which is when it matters most.
        telemetry = HostTelemetry(
            interval_s=args.telemetry_interval,
            sink_path=run_dir / TELEMETRY_FILENAME,
        )
        executor = Executor(
            provider=provider,
            regulator=regulator,
            ledger=ledger,
            profile_for=config.profile,
            workers=config.workers,
            run_dir=run_dir,
            resume=config.resume,
            batch_id=batch_id,
            telemetry=telemetry,
            progress=print_progress,
            progress_every=args.progress_every,
            deadline_s=args.deadline_s,
        )
        telemetry.counters = executor.counters
        _install_interrupt_handler(executor)
        try:
            report = await executor.run(items)
        finally:
            await provider.close()

    descriptor.items_skipped = report.items_skipped
    descriptor.items_attempted = report.items_attempted
    descriptor.dispositions = dict(report.dispositions)
    descriptor.input_tokens = report.input_tokens
    descriptor.billed_output_tokens = report.billed_output_tokens
    descriptor.notes["workload"] = {
        "path": str(workload.path),
        "name": workload.name,
        "description": workload.description,
    }
    descriptor.notes["execution"] = report.as_record()
    descriptor.finish()
    descriptor.write(run_dir)

    _print_report(report, run_dir)
    # Non-zero when nothing usable came back, so a scheduler notices.
    return 0 if report.completed else 1


def _print_report(report: Any, run_dir: Path) -> None:
    latency = report.latency
    print("\n--- run report ---")
    print(f"  attempted     {report.items_attempted} (skipped {report.items_skipped})")
    print(f"  dispositions  {dict(report.dispositions)}")
    print(f"  completion    {report.completion_rate:.1%}   clipped {report.clipped_rate:.1%}")
    print(f"  duration      {report.duration_s:.1f}s   throughput {report.throughput_rps:.2f} req/s")
    print(f"  tokens        in={report.input_tokens:,}  billed_out={report.billed_output_tokens:,}")
    if report.cached_input_tokens:
        print(f"  cached input  {report.cached_input_tokens:,}  (implicit caching touched this run)")
    print(
        f"  latency ms    p50={latency.elapsed_p50:.0f} p95={latency.elapsed_p95:.0f} "
        f"p99={latency.elapsed_p99:.0f} max={latency.elapsed_max:.0f}"
    )
    # The split that says whose ceiling we hit.
    print(
        f"  of which      upstream p95={latency.upstream_p95:.0f}  "
        f"queue p95={latency.dispatch_p95:.0f}  gate p95={latency.gate_p95:.0f}"
    )
    breakdown = report.time_breakdown
    if breakdown.total_ms > 0:
        shares = breakdown.shares()
        print("  time spent    " + "  ".join(
            f"{name.replace('_ms','')}={shares[name]:.1%}"
            for name in ("waiting_upstream_ms", "queued_for_worker_ms",
                         "gated_by_budget_ms", "writing_ms",
                         "decoding_ms", "other_overhead_ms")
        ))
    print(f"  regulator     {report.regulator}")
    ledger_stats = report.ledger or {}
    if ledger_stats.get("persisting"):
        parts = [
            f"{name}={s['records']}rec/{s['bytes']:,}b"
            for name, s in ledger_stats.items()
            if isinstance(s, dict)
        ]
        print(f"  ledger        {'  '.join(parts)}   total={ledger_stats['total_bytes']:,}b")
    else:
        print("  ledger        nothing persisted")
    if report.telemetry:
        telemetry = report.telemetry
        print(
            f"  host          loop lag max={telemetry.loop_lag_ms_max:.0f}ms  "
            f"cpu max={telemetry.cpu_percent_max}%  "
            f"rss max={telemetry.rss_mb_max or 0:.0f}MB  "
            f"disk write max={telemetry.disk_write_kb_s_max or 0:.0f}KB/s"
        )
        print(
            f"  peak rates    {telemetry.requests_per_s_max:.2f} req/s  "
            f"{telemetry.output_tokens_per_s_max:.0f} out-tok/s  "
            f"in-flight max={telemetry.in_flight_max}  "
            f"({telemetry.samples} samples)"
        )
        for warning in telemetry.warnings:
            print(f"  WARNING       {warning}")
    if report.stopped_early:
        print("  NOTE          stopped early; rerun to resume")
    print(f"\n  records  {run_dir / 'observations-0.jsonl'}")
    print(f"  descriptor {run_dir / 'run.json'}")


def _install_interrupt_handler(executor: Executor) -> None:
    """Ctrl-C finishes in-flight requests rather than abandoning them.

    They have already been paid for; throwing away their responses buys
    nothing and loses the evidence.
    """

    def handler(*_: Any) -> None:
        print("\ninterrupt: finishing in-flight requests, then stopping...", flush=True)
        executor.stop()

    try:
        signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError):  # pragma: no cover - not on the main thread
        pass


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    provider: dict[str, Any] = {}
    regulator: dict[str, Any] = {}
    if args.project:
        provider["project"] = args.project
    if args.location:
        provider["location"] = args.location
    if args.concurrency:
        provider["max_concurrent"] = args.concurrency
        regulator["max_concurrent"] = args.concurrency
    if args.token_budget:
        regulator["token_budget_per_min"] = args.token_budget
    if args.workers:
        overrides["workers"] = args.workers
    if args.no_resume:
        overrides["resume"] = False
    if args.persist is not None:
        overrides["ledger"] = {
            "observations": args.persist in ("all", "observations"),
            "responses": args.persist == "all",
        }
    if provider:
        overrides["provider"] = provider
    if regulator:
        overrides["regulator"] = regulator
    return overrides


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True, help="workload JSON file")
    parser.add_argument("--run", default=None, help="results subfolder name (default: the workload's name)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests")
    parser.add_argument("--confirm", action="store_true", help="actually issue requests")
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="max in flight; sets both the connection pool and the regulator bound",
    )
    parser.add_argument("--token-budget", type=int, default=None, help="output tokens/min")
    parser.add_argument("--deadline-s", type=float, default=None, help="stop after N seconds")
    parser.add_argument(
        "--persist",
        choices=("all", "observations", "none"),
        default=None,
        help="what to write: all (default), observations only (drops answer "
             "text, roughly half the IO), or none (removes the ledger from the "
             "measurement)",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--telemetry-interval", type=float, default=1.0,
                        help="seconds between telemetry samples")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
