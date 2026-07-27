"""Experiment runner.

Spending gate: every invocation prints the full plan and an estimated cost, and
**does nothing without `--confirm`**. Making the dry run the default means the
expensive mistake requires an extra deliberate flag, rather than the safe path
requiring one you might forget.

    python -m bench.run --experiment sweep              # plan + cost, spends nothing
    python -m bench.run --experiment sweep --confirm    # actually runs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.analyze import render_markdown, summarize
from bench.harness import RunConfig, RunResult, run_closed_loop, run_open_loop
from bench.pricing import PRICING_CHECKED, PRICING_SOURCE, estimate_cost
from bench.record import RunWriter, read_run
from bench.workloads import WORKLOADS
from llm.concurrency import AdaptiveLimiter, Limiter, StaticLimiter
from llm.gemini import DEFAULT_MODEL, Gemini, _aclose_genai_client
from llm.retry import RetryPolicy

DEFAULT_RESULTS_DIR = Path("bench/results")


@dataclass
class RunSpec:
    """One run's full specification: workload, drive mode, limits and budget."""

    label: str
    workload: str = "short"
    mode: str = "closed"
    concurrency: int | None = None
    rate_rps: float | None = None
    n_requests: int | None = None
    duration_s: float | None = None
    reasoning_tokens: int | None = 0
    stream: bool = False
    limiter: str = "static"
    max_attempts: int = 4
    est_requests: int = 0
    """Used only for the pre-flight cost estimate.

    ⚠️ For duration-bounded runs this is a guess at throughput, and it is a bad
    one: the first soak estimated 1,200 requests and issued 10,301, overshooting
    its cost estimate by 4x. Prefer `n_requests` when the budget matters."""
    warm_client: bool = True
    """Share one HTTP client (and therefore one connection pool) across every arm
    of the experiment, after an explicit warm-up.

    Defaults to True because the alternative silently confounds every comparison
    this harness exists to make. Pool warmth is worth ~37% throughput and the
    entire latency tail in this repo's own measurements, so an experiment whose
    arms each build a fresh pool is comparing connection establishment as much
    as the variable under test — which is exactly the flaw that invalidated the
    first concurrency sweep.

    Set False only for a run that deliberately measures cold-start cost."""
    notes: str = ""

    def build_limiter(self) -> Limiter:
        """Build the limiter this spec calls for."""
        base = self.concurrency or 16
        if self.limiter == "aimd":
            return AdaptiveLimiter(limit=max(2, base // 4), min_limit=1, max_limit=base * 4)
        return StaticLimiter(base)


def _sweep() -> list[RunSpec]:
    """Closed-loop concurrency ladder: locate the knee."""
    return [
        RunSpec(
            label=f"sweep-c{c}",
            concurrency=c,
            n_requests=c * 12,
            est_requests=c * 12,
            # Deliberately cold: this is the run whose confounded tail motivated
            # `warmsweep`. Kept as-is so the two remain comparable.
            warm_client=False,
            notes="closed loop, cold pool per level; superseded by warmsweep",
        )
        for c in (1, 2, 4, 8, 16, 32, 64)
    ]


def _openloop() -> list[RunSpec]:
    """Fixed arrival rates: honest tail latency and queue growth."""
    return [
        RunSpec(
            label=f"open-{rate}rps",
            mode="open",
            rate_rps=rate,
            duration_s=60,
            est_requests=int(rate * 60),
            notes="Poisson arrivals; watch queue_delay for coordinated omission",
        )
        for rate in (1, 2, 4, 8)
    ]


def _thinking() -> list[RunSpec]:
    """The dominant cost/latency lever, isolated at fixed concurrency."""
    return [
        RunSpec(
            label=f"think-{'dynamic' if budget == -1 else budget}",
            concurrency=8,
            n_requests=60,
            est_requests=60,
            reasoning_tokens=budget,
            notes="thinking budget ablation",
        )
        for budget in (0, 512, 2048, -1)
    ]


def _soak() -> list[RunSpec]:
    """Sustained load at fixed concurrency; looks for drift over time."""
    return [
        RunSpec(
            label="soak",
            concurrency=16,
            duration_s=600,
            warm_client=False,  # single 10-minute arm; warms itself in seconds
            # Measured: this run issues ~1,030/min at c=16. The original 1,200
            # guess under-priced it by 8.6x and spent $1.27 against a $0.31
            # estimate. Duration-bounded runs must be estimated from observed
            # throughput, not from a hopeful round number.
            est_requests=10_300,
            notes="sustained; looks for DSQ drift, leaks, connection churn",
        )
    ]


def _payload() -> list[RunSpec]:
    """Input and output size scaling across the four workloads."""
    return [
        RunSpec(
            label=f"payload-{name}",
            workload=name,
            concurrency=8,
            n_requests=40,
            est_requests=40,
            notes="input/output size scaling; tight_budget probes MAX_TOKENS-in-thinking",
        )
        for name in ("short", "long_input", "long_output", "tight_budget")
    ]


def _streaming() -> list[RunSpec]:
    """Streaming against non-streaming, with thinking on and off."""
    return [
        RunSpec(
            label=f"stream-{'on' if stream else 'off'}-think-{budget}",
            concurrency=8,
            n_requests=40,
            est_requests=40,
            stream=stream,
            reasoning_tokens=budget,
            notes="does streaming hide thinking latency, or only reveal it later?",
        )
        for stream in (False, True)
        for budget in (0, -1)
    ]


def _limiter() -> list[RunSpec]:
    """AIMD vs a fixed cap at matched offered load — justifies the abstraction change."""
    return [
        RunSpec(
            label=f"limiter-{kind}",
            concurrency=64,
            n_requests=300,
            est_requests=300,
            limiter=kind,
            notes="same offered load, different admission control",
        )
        for kind in ("static", "aimd")
    ]


def _sweep_warm() -> list[RunSpec]:
    """The sweep, with the confounds removed.

    The first sweep gave every level a fresh client and as few as 12 requests,
    and its tail (2.4% of requests over 5s, p99 6-11s) could not be attributed:
    fresh-pool effects, small samples, and time-of-run were all varying at once.
    A 10-minute soak on a warm client saw 0 of 10,301 requests exceed 5s.

    This shares one connection pool across every level after an explicit warm-up
    and floors the sample size at 100, so the low-concurrency p95s mean
    something and the only variable left is concurrency.
    """
    return [
        RunSpec(
            label=f"warmsweep-c{c}",
            concurrency=c,
            n_requests=max(100, c * 12),
            est_requests=max(100, c * 12),
            warm_client=True,
            notes="shared warm pool; >=100 samples per level",
        )
        for c in (1, 2, 4, 8, 16, 32, 64)
    ]


def _thinking_isolated() -> list[RunSpec]:
    """Thinking cost with the output cap out of the way.

    The first ablation ran against a 512-token cap while sweeping the budget up
    to 2048. Because `max_output_tokens` covers thinking *and* visible output,
    that measured the two parameters colliding — 98% truncation at budget 2048 —
    rather than what thinking costs. Here the cap is 4096, far above every
    budget under test.
    """
    return [
        RunSpec(
            label=f"think2-{'dynamic' if budget == -1 else budget}",
            workload="roomy",
            concurrency=8,
            n_requests=60,
            est_requests=60,
            reasoning_tokens=budget,
            warm_client=True,
            notes="thinking isolated from the output cap",
        )
        for budget in (0, 512, 2048, -1)
    ]


def _smoke() -> list[RunSpec]:
    """Twenty requests: integration check and usage-metadata verification."""
    return [
        RunSpec(
            label="smoke",
            concurrency=4,
            n_requests=20,
            est_requests=20,
            warm_client=False,  # one arm; nothing to compare against
            notes="integration check + usage-metadata verification",
        )
    ]


EXPERIMENTS: dict[str, Callable[[], list[RunSpec]]] = {
    "smoke": _smoke,
    "sweep": _sweep,
    "warmsweep": _sweep_warm,
    "openloop": _openloop,
    "thinking": _thinking,
    "thinking2": _thinking_isolated,
    "soak": _soak,
    "payload": _payload,
    "streaming": _streaming,
    "limiter": _limiter,
}


@dataclass
class Plan:
    """A costed experiment plan, shown before anything is sent."""

    experiment: str
    specs: list[RunSpec]
    model: str
    est_requests: int = 0
    est_cost_usd: float = 0.0
    per_spec: list[tuple[str, int, float]] = field(default_factory=list)


def build_plan(experiment: str, model: str = DEFAULT_MODEL, only: str | None = None) -> Plan:
    """Cost an experiment without issuing any requests.

    `only` must be applied here as well as at run time. Without it the plan
    priced the whole experiment while the run issued a single arm, so the
    closing "Actual: N requests ($X estimated)" reconciliation — the only
    estimate-versus-actual check there is — compared unrelated numbers.
    """
    specs = EXPERIMENTS[experiment]()
    if only:
        specs = [s for s in specs if s.label == only]
    plan = Plan(experiment=experiment, specs=specs, model=model)

    for spec in specs:
        workload = WORKLOADS[spec.workload]
        # Thinking is billed at the output rate, so a dynamic-thinking run costs
        # materially more than the same run with thinking off. Estimating both
        # the same way is how a "cheap" ablation surprises you.
        thinking_extra = 0
        if spec.reasoning_tokens is None or spec.reasoning_tokens < 0:
            thinking_extra = 700  # rough dynamic-thinking allowance
        elif spec.reasoning_tokens > 0:
            thinking_extra = spec.reasoning_tokens

        cost = estimate_cost(
            model,
            spec.est_requests,
            workload.approx_input_tokens,
            workload.approx_output_tokens + thinking_extra,
        )
        plan.est_requests += spec.est_requests
        plan.est_cost_usd += cost
        plan.per_spec.append((spec.label, spec.est_requests, cost))

    # Warm-up requests are paid for too, so they belong in the number that gates
    # spending rather than being invisible to it.
    warmup = warmup_requests_for(specs)
    if warmup:
        short = WORKLOADS["short"]
        cost = estimate_cost(model, warmup, short.approx_input_tokens, short.approx_output_tokens)
        plan.est_requests += warmup
        plan.est_cost_usd += cost
        plan.per_spec.insert(0, ("(connection warm-up)", warmup, cost))

    return plan


def render_plan(plan: Plan) -> str:
    """Render a plan as the table printed before every run."""
    lines = [
        f"Experiment: {plan.experiment}   model: {plan.model}",
        "",
        f"{'run':<28} {'est reqs':>9} {'est cost':>10}",
        f"{'-' * 28} {'-' * 9} {'-' * 10}",
    ]
    for label, reqs, cost in plan.per_spec:
        lines.append(f"{label:<28} {reqs:>9} {'$' + format(cost, '.4f'):>10}")
    lines += [
        f"{'-' * 28} {'-' * 9} {'-' * 10}",
        f"{'TOTAL':<28} {plan.est_requests:>9} {'$' + format(plan.est_cost_usd, '.4f'):>10}",
        "",
        f"Estimate only — rates from {PRICING_SOURCE} as of {PRICING_CHECKED}.",
        "Duration-bounded runs estimate request counts; actuals will differ.",
    ]
    return "\n".join(lines)


def _make_provider(
    spec: RunSpec,
    model: str,
    project: str | None,
    location: str | None,
    shared_client: Any | None = None,
) -> Gemini:
    """Build a provider configured for one run spec."""
    return Gemini(
        project=project,
        location=location,
        model=model,
        limiter=spec.build_limiter(),
        retry_policy=RetryPolicy(max_attempts=spec.max_attempts),
        thinking_budget=spec.reasoning_tokens,
        client=shared_client,
    )


def _build_shared_client(project: str, location: str | None) -> Any:
    """Build a `genai.Client` to be shared across an experiment's runs."""
    from google import genai
    from google.genai import types as genai_types

    return genai.Client(
        enterprise=True,
        project=project,
        location=location or "us-central1",
        http_options=genai_types.HttpOptions(timeout=int(DEFAULT_TIMEOUT_MS), retry_options=None),
    )


DEFAULT_TIMEOUT_MS = 120_000


def warmup_requests_for(specs: list[RunSpec]) -> int:
    """How many paid warm-up requests an experiment issues before measuring."""
    if not any(s.warm_client for s in specs):
        return 0
    return max((s.concurrency or 8) for s in specs) * 2


async def _warm_up(
    *,
    model: str,
    project: str | None,
    location: str | None,
    client: Any,
    concurrency: int,
    out_dir: Path,
) -> list[Any]:
    """Open the connection pool before anything is measured.

    Warm-up results are excluded from the *measurements* — that is the point,
    since these are precisely the requests paying TLS handshakes — but they are
    real paid requests, so they are returned to be counted in the spend totals.
    Left unreturned, a warm sweep sent 128 requests that appeared in neither the
    dry-run estimate nor the reported actuals.
    """
    spec = RunSpec(label="warmup", concurrency=concurrency, n_requests=concurrency * 2)
    provider = _make_provider(spec, model, project, location, shared_client=client)
    config = RunConfig(workload=WORKLOADS["short"], reasoning_tokens=0, label="warmup")

    # Persisted like any other run, flagged so analysis can exclude it from
    # measurements while still seeing the spend. Counting it only in memory left
    # `bench.analyze` — which the README says produces every number in the
    # write-up — unable to see 128 paid requests.
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = out_dir / f"warmup-{stamp}.jsonl"
    meta = {
        "label": "warmup",
        "mode": "closed_loop",
        "model": model,
        "location": location,
        "workload": "short",
        "excluded_from_measurements": True,
        "started_at": time.time(),
    }
    try:
        with RunWriter(path, meta) as writer:
            result = await run_closed_loop(
                provider, config, concurrency=concurrency, n_requests=concurrency * 2, writer=writer
            )
            writer.finalize({"ended_at": result.ended_at, "health_warnings": []})
    except BaseException as exc:
        # Same contract as `_run_spec`: warm-up requests are paid for, so
        # whatever reached disk before the failure has to reach the totals.
        with suppress(Exception):
            _, partial, _ = read_run(path)
            exc.partial_records = partial
            exc.partial_path = path
        raise
    return result.records


async def _run_spec(
    spec: RunSpec,
    *,
    model: str,
    project: str | None,
    location: str | None,
    out_dir: Path,
    shared_client: Any | None = None,
) -> RunResult:
    """Execute one spec, writing its records to a new run file."""
    provider = _make_provider(spec, model, project, location, shared_client=shared_client)
    config = RunConfig(
        workload=WORKLOADS[spec.workload],
        reasoning_tokens=spec.reasoning_tokens,
        stream=spec.stream,
        label=spec.label,
    )

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = out_dir / f"{spec.label}-{stamp}.jsonl"
    meta: dict[str, Any] = {
        "label": spec.label,
        "mode": "open_loop" if spec.mode == "open" else "closed_loop",
        "model": model,
        "location": location,
        "workload": spec.workload,
        "spec": spec.__dict__,
        "started_at": time.time(),
    }

    try:
        with RunWriter(path, meta) as writer:
            if spec.mode == "open":
                result = await run_open_loop(
                    provider,
                    config,
                    rate_rps=spec.rate_rps or 1.0,
                    duration_s=spec.duration_s or 60,
                    writer=writer,
                )
            else:
                result = await run_closed_loop(
                    provider,
                    config,
                    concurrency=spec.concurrency or 8,
                    n_requests=spec.n_requests,
                    duration_s=spec.duration_s,
                    writer=writer,
                )

            # Still inside the writer's context: post-run findings have to reach
            # the file, or a re-analysis cannot see that this run was degraded.
            writer.finalize(
                {
                    "mode": result.mode,
                    "ended_at": result.ended_at,
                    "health_warnings": result.health_warnings,
                    **{k: v for k, v in result.meta.items() if k != "limiter"},
                }
            )
    except BaseException as exc:
        # Requests already issued were paid for and are already on disk. Without
        # carrying them out, an abort mid-run made the closing "Actual: N
        # requests, $X" line understate the spend for the very run that failed —
        # the case where the reconciliation matters most.
        with suppress(Exception):
            _, partial, _ = read_run(path)
            exc.partial_records = partial
            exc.partial_path = path
        raise
    finally:
        # A shared client outlives this run; closing it here would leave every
        # later run in the experiment with a dead connection pool.
        if shared_client is None:
            try:
                await provider.aclose()
            except Exception as close_exc:
                # A cleanup failure must not replace the in-flight exception.
                # This `finally` runs *outside* the recovery handler above, so a
                # raise here would surface an exception carrying no
                # `partial_records` — discarding the accounting for requests
                # that were already issued, paid for, and written to disk.
                print(f"⚠️  provider cleanup failed ({type(close_exc).__name__}: {close_exc});")
                print("    records for this run are on disk and still counted.")

    result.meta["path"] = str(path)
    result.meta["label"] = spec.label
    result.meta["mode"] = result.mode
    return result


async def run_experiment(
    experiment: str,
    *,
    model: str,
    project: str | None,
    location: str | None,
    out_dir: Path,
    only: str | None = None,
) -> list[RunResult]:
    """Run every spec in an experiment, sharing a warm client where asked."""
    specs = EXPERIMENTS[experiment]()
    if only:
        specs = [s for s in specs if s.label == only]
        if not specs:
            raise SystemExit(f"no run labeled {only!r} in experiment {experiment!r}")

    # ASYNC240: a blocking syscall in an async function, but it runs once before
    # any load is offered. Pulling in anyio to avoid one mkdir would be a
    # dependency for nothing.
    out_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240

    shared_client = None
    warmup_records: list[Any] = []
    results = []

    # The try opens *before* the first paid request rather than after the
    # warm-up. Three separate findings were "path X issues requests but sits
    # outside the recovery/cleanup scope" — the non-shared aclose, the shared
    # aclose, and the warm-up. Widening the boundary fixes the class instead of
    # adding a fourth bespoke guard: everything that can spend money is now
    # inside one try, so nothing can be paid for and then dropped from the
    # totals.
    try:
        if any(s.warm_client for s in specs) and project:
            peak = max((s.concurrency or 8) for s in specs)
            shared_client = _build_shared_client(project, location)
            print(f"warming shared connection pool to concurrency {peak}...")
            warmup_records = await _warm_up(
                model=model,
                project=project,
                location=location,
                client=shared_client,
                concurrency=peak,
                out_dir=out_dir,
            )

        for spec in specs:
            print(f"\n▶ {spec.label} — {spec.notes}")
            result = await _run_spec(
                spec,
                model=model,
                project=project,
                location=location,
                out_dir=out_dir,
                shared_client=shared_client if spec.warm_client else None,
            )
            summary = summarize(
                result.records,
                meta={
                    **result.meta,
                    "run_id": result.run_id,
                    # Without this the console summary falls back to the first
                    # request while `bench.analyze` uses the persisted run start,
                    # so the two disagree on open-loop throughput.
                    "started_at": result.started_at,
                },
                health_warnings=result.health_warnings,
            )
            print(render_markdown(summary))
            results.append(result)
    except Exception as exc:
        # Do not let run 5 of 7 discard the accounting for runs 1-4. Money was
        # spent; the reconciliation matters most precisely when something went
        # wrong, and an exception escaping here used to take the whole
        # "Actual: N requests, $X" line with it.
        # The aborted run's own requests were paid for too. `_run_spec` reads
        # back whatever it persisted before failing and attaches it, so the
        # reconciliation covers the run that failed rather than stopping short
        # of it — the case where an accurate spend figure matters most.
        partial = getattr(exc, "partial_records", None) or []
        if partial:
            results.append(
                RunResult(
                    run_id="aborted",
                    mode="closed_loop",
                    records=partial,
                    started_at=0.0,
                    ended_at=0.0,
                    meta={
                        "label": "aborted-run",
                        "path": str(getattr(exc, "partial_path", "")),
                        "aborted": True,
                    },
                    health_warnings=["run aborted; these records are partial"],
                )
            )
        print(f"\n⚠️  experiment aborted after {len(results)} run(s): {type(exc).__name__}: {exc}")
        print(
            f"    Recovered {len(partial)} record(s) from the aborted run; "
            "totals below include them."
        )
    finally:
        if warmup_records:
            results.append(
                RunResult(
                    run_id="warmup",
                    mode="closed_loop",
                    records=warmup_records,
                    started_at=0.0,
                    ended_at=0.0,
                    meta={"label": "warmup", "excluded_from_measurements": True},
                    health_warnings=[],
                )
            )
        if shared_client is not None:
            # Guarded for the same reason `_run_spec`'s aclose is: this runs in a
            # `finally`, so an exception here replaces whatever was propagating
            # and prevents `run_experiment` from returning at all — discarding
            # every completed run's accounting, after the money was spent. The
            # non-shared path was fixed one round earlier; this is its sibling.
            try:
                await _aclose_genai_client(shared_client)
            except Exception as close_exc:
                print(f"⚠️  shared client cleanup failed ({type(close_exc).__name__}: {close_exc});")
                print("    all completed runs remain counted in the totals below.")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Prints the plan; spends nothing without --confirm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="actually issue requests and spend money. Without it, prints the plan only.",
    )
    parser.add_argument("--only", default=None, help="run a single labeled run from the experiment")
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT"))
    parser.add_argument("--location", default=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    plan = build_plan(args.experiment, args.model, only=args.only)
    print(render_plan(plan))

    if not args.confirm:
        print("\nDry run — nothing was sent. Re-run with --confirm to execute.")
        return 0

    if not args.project:
        raise SystemExit("--project or GOOGLE_CLOUD_PROJECT is required to run")

    results = asyncio.run(
        run_experiment(
            args.experiment,
            model=args.model,
            project=args.project,
            location=args.location,
            out_dir=args.out,
            only=args.only,
        )
    )

    actual_cost = sum(sum(r.cost_usd for r in result.records) for result in results)
    actual_requests = sum(len(result.records) for result in results)
    print(
        f"\nActual: {actual_requests} requests, ${actual_cost:.4f} "
        f"(estimated ${plan.est_cost_usd:.4f})"
    )
    print(json.dumps([r.meta.get("path") for r in results], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
