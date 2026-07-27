"""Analysis and chart generation.

Every number quoted in the write-up is produced here from a committed JSONL run
file, so the write-up can be regenerated and checked rather than trusted.

The organizing idea is that a single "error rate" is not a well-defined
quantity, and reporting one is how two honest measurements of the same endpoint
end up disagreeing by an order of magnitude:

  * **Offered-attempt error rate** — failed HTTP attempts / total HTTP attempts.
    This is what the service did. Retries are counted, because they happened.
  * **Delivered-request failure rate** — requests with no usable answer / total
    requests. This is what the caller experienced, after retries did their job.

A backend can simultaneously show 30% on the first and 0% on the second. Both
matter and they mean different things: the first is your headroom, the second is
your SLO. This module always reports both, side by side.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bench.pricing import cost_of
from bench.record import RequestRecord, read_run
from llm.types import Usage


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile. `q` in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    """Percentile bundle plus n, mean and max for one series."""
    return {
        "n": len(values),
        "mean": (sum(values) / len(values)) if values else float("nan"),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else float("nan"),
    }


@dataclass
class Summary:
    """Everything computed from one run, in the shape the write-up quotes."""

    run_id: str
    mode: str
    label: str

    requests: int = 0
    wall_clock_s: float = 0.0

    # --- the two error rates, never one ---
    total_attempts: int = 0
    failed_attempts: int = 0
    offered_attempt_error_rate: float = 0.0
    """Failed HTTP attempts / all HTTP attempts. What the service did."""
    delivered_failure_rate: float = 0.0
    """Requests that yielded no usable answer / all requests. What the caller saw."""

    throttled_attempts: int = 0
    throttle_rate: float = 0.0
    server_error_attempts: int = 0

    outcomes: dict[str, int] = field(default_factory=dict)
    error_classes: dict[str, int] = field(default_factory=dict)
    retry_status_codes: dict[str, int] = field(default_factory=dict)
    serving_tiers: dict[str, int] = field(default_factory=dict)

    goodput_rps: float = 0.0
    """Successful answers per second — the only throughput number worth quoting."""
    attempted_rps: float = 0.0

    latency: dict[str, float] = field(default_factory=dict)
    latency_clean: dict[str, float] = field(default_factory=dict)
    """Service time of requests that needed no retry.

    End-to-end latency minus this client's own waiting — limiter admission and
    backoff. It previously subtracted neither while being described as isolating
    service time, so in the AIMD run (64 workers behind a limit of 16) it
    reported queueing as if the service had been slow.

    Note the committed archive predates `admission_wait_s`, so those records
    carry 0.0 and this equals end-to-end latency for them."""
    latency_retried: dict[str, float] = field(default_factory=dict)
    ttft: dict[str, float] = field(default_factory=dict)
    queue_delay: dict[str, float] = field(default_factory=dict)
    admission_wait: dict[str, float] = field(default_factory=dict)
    """Time blocked on our own limiter. The signal `queue_delay` cannot see."""
    backoff_s_total: float = 0.0

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_share: float = 0.0
    """Reasoning tokens / billable output tokens. The invisible half of the bill."""
    output_tokens_per_s: float = 0.0

    cost_usd: float = 0.0
    cost_per_success_usd: float = 0.0
    wasted_cost_usd: float = 0.0
    """Spend on requests that produced no usable answer.

    A **floor**, not a total: a request that errored has no usage attached, so
    tokens the model generated before the failure are not counted. See
    `unpriced_failures`."""
    unpriced_failures: int = 0
    """Failed requests contributing $0 because no usage survived the exception.
    A non-zero value means `wasted_cost_usd` understates the waste."""
    waste_share: float = 0.0

    reasoning_latency_corr: float | None = None
    reasoning_latency_slope_s_per_ktok: float | None = None
    """Seconds of latency per 1000 reasoning tokens. Turns an unexplained bimodal
    tail into a measured cause."""

    health_warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Plain-dict form, for JSON output."""
        return asdict(self)


def _corr_and_slope(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, float | None]:
    """Pearson r and OLS slope, or (None, None) when undefined."""
    n = len(xs)
    if n < 3:
        return None, None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    if sxx <= 0 or syy <= 0:
        return None, None
    return sxy / math.sqrt(sxx * syy), sxy / sxx


def summarize(
    records: Sequence[RequestRecord],
    *,
    meta: dict[str, Any] | None = None,
    health_warnings: Iterable[str] = (),
) -> Summary:
    """Reduce a run's records to a `Summary`."""
    meta = meta or {}
    summary = Summary(
        run_id=meta.get("run_id", records[0].run_id if records else "unknown"),
        mode=meta.get("mode", "unknown"),
        label=meta.get("label", ""),
        health_warnings=list(health_warnings) or list(meta.get("health_warnings", [])),
    )
    if not records:
        return summary

    summary.requests = len(records)
    # Prefer the run's own start over the first request's.
    #
    # Under Poisson arrivals the first request lands some way into the run — 1.86s
    # into the 1 rps run — and starting the denominator there discards a real
    # interval of the experiment, inflating the rate (51.6/min reported against
    # 50.0/min actually offered). Closed-loop runs begin issuing immediately, so
    # the two agree there.
    first_request = min(r.started_at for r in records)
    start = meta.get("started_at") or first_request
    if start > first_request:  # metadata written after the first record
        start = first_request
    end = max(r.started_at + r.latency_s for r in records)
    summary.wall_clock_s = max(end - start, 1e-9)

    successes = [r for r in records if r.succeeded]

    # `attempts` is the number of tries; `retry_status_codes` has one entry per
    # *failed* try, including the final one when the request gave up. So both
    # are already exact and neither needs a +1 fudge.
    #
    # An earlier version computed `max(attempts, retry_count + 1)` and separately
    # added 1 per errored request, then counted `status_code` on top of the
    # per-attempt codes. That over-counted attempts, failures, and 429s by one
    # each per errored request — inflating the offered-attempt error rate, which
    # is the metric this whole module exists to report correctly.
    # A request that errored had *every* attempt fail; one that succeeded failed
    # only the attempts it retried.
    #
    # Two bugs have lived here. The first over-counted by adding 1 per errored
    # request on top of the retry events. The over-correction then counted only
    # retry events — which made a terminal failure (400/401 on the first try,
    # so one failed attempt and zero retry events) invisible, and a run where
    # every single request was rejected reported a 0% offered-attempt error
    # rate. Deriving from `attempts` for failures handles both.
    summary.total_attempts = sum(r.attempts for r in records)
    summary.failed_attempts = sum(
        r.attempts if r.outcome == "error" else len(r.retry_status_codes) for r in records
    )
    summary.offered_attempt_error_rate = (
        summary.failed_attempts / summary.total_attempts if summary.total_attempts else 0.0
    )
    summary.delivered_failure_rate = 1 - len(successes) / summary.requests

    codes: dict[str, int] = {}
    for record in records:
        for code in record.retry_status_codes:
            codes[str(code)] = codes.get(str(code), 0) + 1
        # A terminal failure never becomes a retry event, so its status would
        # otherwise be missing from the breakdown entirely.
        if record.outcome == "error" and len(record.retry_status_codes) < record.attempts:
            codes[str(record.status_code)] = codes.get(str(record.status_code), 0) + 1
    summary.retry_status_codes = dict(sorted(codes.items()))
    summary.throttled_attempts = codes.get("429", 0)
    summary.throttle_rate = (
        summary.throttled_attempts / summary.total_attempts if summary.total_attempts else 0.0
    )
    summary.server_error_attempts = sum(
        n for c, n in codes.items() if c.isdigit() and 500 <= int(c) < 600
    )

    for record in records:
        summary.outcomes[record.outcome] = summary.outcomes.get(record.outcome, 0) + 1
        if record.error_class:
            summary.error_classes[record.error_class] = (
                summary.error_classes.get(record.error_class, 0) + 1
            )
        if record.serving_tier:
            summary.serving_tiers[record.serving_tier] = (
                summary.serving_tiers.get(record.serving_tier, 0) + 1
            )

    summary.goodput_rps = len(successes) / summary.wall_clock_s
    summary.attempted_rps = summary.requests / summary.wall_clock_s

    summary.latency = _percentiles([r.latency_s for r in successes])
    summary.latency_clean = _percentiles(
        [
            max(0.0, r.latency_s - r.admission_wait_s - r.backoff_s)
            for r in successes
            if r.retry_count == 0
        ]
    )
    summary.latency_retried = _percentiles([r.latency_s for r in successes if r.retry_count > 0])
    ttfts = [r.ttft_s for r in successes if r.ttft_s is not None]
    if ttfts:
        summary.ttft = _percentiles(ttfts)
    queue_delays = [r.queue_delay_s for r in records if r.queue_delay_s is not None]
    if queue_delays:
        summary.queue_delay = _percentiles(queue_delays)
    summary.backoff_s_total = sum(r.backoff_s for r in records)
    admission = [r.admission_wait_s for r in records if r.admission_wait_s]
    if admission:
        summary.admission_wait = _percentiles(admission)

    summary.input_tokens = sum(r.input_tokens for r in records)
    summary.output_tokens = sum(r.output_tokens for r in records)
    summary.reasoning_tokens = sum(r.reasoning_tokens for r in records)
    if summary.output_tokens:
        summary.reasoning_share = summary.reasoning_tokens / summary.output_tokens
    summary.output_tokens_per_s = summary.output_tokens / summary.wall_clock_s

    # Recompute from tokens rather than trusting the `cost_usd` frozen into each
    # record at run time. Rates change and get corrected — this repo shipped the
    # Batch rate card for on-demand traffic, understating every figure 2x — but
    # token counts are facts. Deriving cost at analysis time makes a rate fix
    # retroactively correct the whole archive; `record.cost_usd` remains as an
    # audit trail of what was believed when the run happened.
    def _cost(record: RequestRecord) -> float:
        if not (record.input_tokens or record.output_tokens):
            return 0.0
        return cost_of(
            record.model or "gemini-2.5-flash",
            Usage(
                input_tokens=record.input_tokens,
                output_tokens=record.output_tokens,
                cached_input_tokens=record.cached_input_tokens,
            ),
        )

    summary.cost_usd = sum(_cost(r) for r in records)
    summary.wasted_cost_usd = sum(_cost(r) for r in records if not r.succeeded)
    summary.unpriced_failures = sum(1 for r in records if r.outcome == "error" and not _cost(r))
    if summary.cost_usd:
        summary.waste_share = summary.wasted_cost_usd / summary.cost_usd
    if successes:
        # Deliberately total cost over *successful* answers, not cost over all
        # requests: money spent on blocked and truncated responses bought
        # nothing, and dividing it away hides it.
        summary.cost_per_success_usd = summary.cost_usd / len(successes)

    # Only clean successes: retried requests carry backoff sleep in their
    # latency, which would masquerade as thinking cost.
    thinking_pop = [r for r in successes if r.retry_count == 0 and r.reasoning_tokens > 0]
    if len(thinking_pop) >= 3:
        corr, slope = _corr_and_slope(
            [float(r.reasoning_tokens) for r in thinking_pop],
            [r.latency_s for r in thinking_pop],
        )
        summary.reasoning_latency_corr = corr
        summary.reasoning_latency_slope_s_per_ktok = slope * 1000 if slope is not None else None

    return summary


def _fmt(value: float, digits: int = 2, suffix: str = "") -> str:
    """Format a float, rendering NaN as an em dash."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}{suffix}"


# Below this many samples a nearest-rank p99 is the second-largest observation,
# i.e. one outlier away from meaningless. AGENTS.md states the rule; this is
# where it is enforced, because the renderer used to print p99 unconditionally
# and the committed archive contains runs whose p99 rests on n=1.
_P99_MIN_SAMPLES = 300


def _pct_row(name: str, series: dict[str, float]) -> str:
    """One percentile row: p50, p95, and p99 only when `n` supports it.

    Every rendered percentile goes through here. Gating just the headline
    latency row left a summary printing `n/a` for its overall p99 beside a
    confidently-stated no-retry p99 drawn from essentially the same 50 samples —
    the rule applied to one row and not its siblings.
    """
    n = int(series.get("n", 0))
    p99 = f"{_fmt(series.get('p99', float('nan')))}s" if n >= _P99_MIN_SAMPLES else f"n/a (n={n})"
    return (
        f"| {name} p50 / p95 / p99 (n={n}) | "
        f"{_fmt(series.get('p50', float('nan')))}s / "
        f"{_fmt(series.get('p95', float('nan')))}s / {p99} |"
    )


def _latency_row(summary: Summary) -> str:
    """Latency percentiles, with n, suppressing p99 when the sample is too small."""
    return _pct_row("Latency", summary.latency)


def render_markdown(summary: Summary) -> str:
    """Render a summary as the markdown table used in the write-up."""
    lines = [
        f"### {summary.label or summary.run_id} (`{summary.mode}`)",
        "",
        f"- Requests: **{summary.requests}** over {_fmt(summary.wall_clock_s, 1)}s",
        f"- Goodput: **{_fmt(summary.goodput_rps)} successful answers/s** "
        f"({_fmt(summary.goodput_rps * 60, 1)}/min)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Offered-attempt error rate | **{_fmt(summary.offered_attempt_error_rate * 100, 1, '%')}** "
        f"({summary.failed_attempts}/{summary.total_attempts} attempts) |",
        f"| Delivered failure rate | **{_fmt(summary.delivered_failure_rate * 100, 1, '%')}** "
        f"({summary.requests - summary.outcomes.get('ok', 0)}/{summary.requests} requests) |",
        f"| 429 attempts | {summary.throttled_attempts} ({_fmt(summary.throttle_rate * 100, 1, '%')}) |",
        f"| 5xx attempts | {summary.server_error_attempts} |",
        _latency_row(summary),
        _pct_row("Service time (no retry, minus our waits)", summary.latency_clean),
        f"| Reasoning share of output tokens | {_fmt(summary.reasoning_share * 100, 1, '%')} |",
        f"| Cost | ${_fmt(summary.cost_usd, 4)} total, "
        f"${_fmt(summary.cost_per_success_usd, 5)}/successful answer |",
        f"| Wasted spend | ${_fmt(summary.wasted_cost_usd, 4)} "
        f"({_fmt(summary.waste_share * 100, 1, '%')})"
        + (
            f", {summary.unpriced_failures} failure(s) unpriced"
            if summary.unpriced_failures
            else ""
        )
        + " |",
    ]

    if summary.ttft:
        lines.append(
            f"| TTFT p50 / p95 | {_fmt(summary.ttft.get('p50', float('nan')))}s / "
            f"{_fmt(summary.ttft.get('p95', float('nan')))}s |"
        )
    if summary.admission_wait:
        lines.append(_pct_row("Limiter admission wait", summary.admission_wait))
    if summary.queue_delay:
        lines.append(_pct_row("Arrival queue delay", summary.queue_delay))
    if summary.reasoning_latency_corr is not None:
        lines.append(
            f"| Latency vs reasoning tokens | r={_fmt(summary.reasoning_latency_corr)}, "
            f"{_fmt(summary.reasoning_latency_slope_s_per_ktok)}s per 1k reasoning tokens |"
        )

    if summary.serving_tiers:
        tiers = ", ".join(f"{k}={v}" for k, v in summary.serving_tiers.items())
        lines += ["", f"Serving tier: {tiers}"]
    if summary.outcomes:
        outcomes = ", ".join(f"{k}={v}" for k, v in sorted(summary.outcomes.items()))
        lines.append(f"Outcomes: {outcomes}")
    if summary.error_classes:
        errors = ", ".join(f"{k}={v}" for k, v in sorted(summary.error_classes.items()))
        lines.append(f"Errors: {errors}")
    if summary.health_warnings:
        lines += ["", "⚠️ **Client health warnings — treat these numbers with suspicion:**"]
        lines += [f"- {w}" for w in summary.health_warnings]

    return "\n".join(lines)


def summarize_file(source: Any) -> Summary:
    """Summarize one run, given a path or a ``bench.archive.RunRef``."""
    meta, records, samples = read_run(source)
    warnings = list(meta.get("health_warnings", []))

    lags = [s.get("event_loop_lag_s", 0.0) for s in samples]
    if lags and max(lags) > 0.25:
        warnings.append(f"event loop lag peaked at {max(lags) * 1000:.0f}ms during this run")
    return summarize(records, meta=meta, health_warnings=warnings)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: summarize runs and optionally regenerate charts."""
    parser = argparse.ArgumentParser(description="Summarize one or more bench run files.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("bench/results")],
        help="run files, an archive, or a directory (default: bench/results)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of markdown")
    parser.add_argument("--charts", type=Path, default=None, help="directory for PNG charts")
    args = parser.parse_args(argv)

    from bench.archive import discover

    refs = discover(*(args.paths or [Path("bench/results")]))
    if not refs:
        print("no runs found")
        return 1

    summaries = [summarize_file(r) for r in refs]

    if args.json:
        print(json.dumps([s.as_dict() for s in summaries], indent=2, default=str))
    else:
        for summary in summaries:
            print(render_markdown(summary))
            print()

    if args.charts:
        from bench.charts import render_all

        written = render_all(refs, args.charts)
        for path in written:
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
