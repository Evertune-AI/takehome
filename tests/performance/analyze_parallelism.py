"""Generates a self-contained Markdown analysis report from benchmark results."""
import argparse
import base64
import io
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_ROOT = Path(__file__).parent / "results"

# Heuristic thresholds used to flag potential client-side pressure.
_CLIENT_CPU_PRESSURE_WARNING_THRESHOLD_PERCENT = 80.0
_CLIENT_EVENT_LOOP_LAG_WARNING_THRESHOLD_MS = 50.0


def resolve_results_dir(value: str) -> Path:
    """Accepts either a results path or an experiment name under RESULTS_ROOT."""
    path = Path(value)
    if path.is_dir():
        return path
    shorthand = RESULTS_ROOT / value
    if shorthand.is_dir():
        return shorthand
    raise FileNotFoundError(f"No such results directory: {value!r} (checked {path} and {shorthand})")


def find_latest_run_id(results_dir: Path) -> str:
    run_dirs = [p for p in results_dir.iterdir() if p.is_dir()]
    if not run_dirs:
        raise FileNotFoundError(f"No runs found under {results_dir}")
    return max(run_dirs, key=lambda p: p.name).name


def load_run(results_dir: Path, run_id: str) -> tuple[dict, list[dict]]:
    run_dir = results_dir / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text())
    raw = [json.loads(line) for line in (run_dir / "raw.jsonl").read_text().splitlines() if line]
    return manifest, raw


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def _error_label(record: dict) -> str:
    scope = record.get("error_scope") or "provider"
    if record["http_status"] == 429:
        base = "429"
    elif record["error_class"] == "GeminiBlockedResponseError":
        base = "Blocked"
    else:
        base = record["error_class"]
    return f"{base} ({scope})"


def _client_pressure_warning(level: dict) -> bool:
    cpu = level.get("peak_cpu_percent")
    lag = level.get("peak_event_loop_lag_ms")
    return (
        (cpu is not None and cpu >= _CLIENT_CPU_PRESSURE_WARNING_THRESHOLD_PERCENT)
        or (lag is not None and lag >= _CLIENT_EVENT_LOOP_LAG_WARNING_THRESHOLD_MS)
    )


def _time_to_first(records: list[dict], level_start: float, predicate) -> float | None:
    matching = [r for r in records if predicate(r)]
    return min(r["timestamp_end"] for r in matching) - level_start if matching else None


TIMELINE_BUCKET_SECONDS = 10.0


def _bucket_timeline(records: list[dict], level_start: float | None) -> list[dict]:
    if level_start is None or not records:
        return []
    buckets: dict[int, list[dict]] = {}
    for r in records:
        idx = int((r["timestamp_end"] - level_start) // TIMELINE_BUCKET_SECONDS)
        buckets.setdefault(idx, []).append(r)

    timeline = []
    for idx in sorted(buckets):
        bucket_records = buckets[idx]
        successes = [r for r in bucket_records if r["success"]]
        success_latencies = [r["latency_ms"] for r in successes]
        window_start = idx * TIMELINE_BUCKET_SECONDS
        timeline.append({
            "window_start_seconds": window_start,
            "window_end_seconds": window_start + TIMELINE_BUCKET_SECONDS,
            "completed_requests": len(bucket_records),
            "successful_requests": len(successes),
            "successful_throughput_rps": len(successes) / TIMELINE_BUCKET_SECONDS,
            "rate_limited_count": sum(1 for r in bucket_records if r["http_status"] == 429),
            "transport_error_count": sum(1 for r in bucket_records if r.get("error_scope") == "transport"),
            "success_mean_latency_ms": statistics.mean(success_latencies) if success_latencies else None,
            "success_p95_latency_ms": percentile(success_latencies, 95),
        })
    return timeline


def summarize_level(level: dict, records: list[dict]) -> dict:
    # `records` are filtered to phase=="measured"
    records = [r for r in records if r["phase"] == "measured"]
    latencies = [r["latency_ms"] for r in records]
    successes = [r for r in records if r["success"]]
    failures = [r for r in records if not r["success"]]
    success_latencies = [r["latency_ms"] for r in successes]
    failure_latencies = [r["latency_ms"] for r in failures]
    request_count = len(records)
    actual_elapsed_seconds = level["actual_elapsed_seconds"]

    level_start = min((r["timestamp_start"] for r in records), default=None)
    time_to_first_429_seconds = (
        _time_to_first(records, level_start, lambda r: r["http_status"] == 429)
        if level_start is not None else None
    )
    time_to_first_transport_failure_seconds = (
        _time_to_first(records, level_start, lambda r: r.get("error_scope") == "transport")
        if level_start is not None else None
    )
    first_failure = min(failures, key=lambda r: r["timestamp_end"], default=None)
    max_in_flight = level.get("max_in_flight")

    total_input_tokens = sum(r["input_tokens"] or 0 for r in records)
    total_output_tokens = sum(r["output_tokens"] or 0 for r in records)
    total_cost_usd = sum(r["estimated_cost_usd"] or 0 for r in records)

    return {
        "parallelism": level["parallelism"],
        "request_count": request_count,
        "success_rate": len(successes) / request_count if request_count else None,
        "error_rate": (request_count - len(successes)) / request_count if request_count else None,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "success_p50_latency_ms": percentile(success_latencies, 50),
        "success_p95_latency_ms": percentile(success_latencies, 95),
        "success_p99_latency_ms": percentile(success_latencies, 99),
        "failure_mean_latency_ms": statistics.mean(failure_latencies) if failure_latencies else None,
        "time_to_first_429_seconds": time_to_first_429_seconds,
        "time_to_first_transport_failure_seconds": time_to_first_transport_failure_seconds,
        "first_failure_class": first_failure["error_class"] if first_failure else None,
        "first_failure_scope": first_failure["error_scope"] if first_failure else None,
        "time_to_first_failure_seconds": (
            (first_failure["timestamp_end"] - level_start)
            if first_failure and level_start is not None else None
        ),
        "rate_limited_count": sum(1 for r in records if r["http_status"] == 429),
        "transport_error_count": sum(1 for r in records if r.get("error_scope") == "transport"),
        "attempt_start_rate_rps": (
            request_count / level["configured_duration_seconds"] if level["configured_duration_seconds"] else None
        ),
        "successful_throughput_rps": (
            len(successes) / actual_elapsed_seconds if actual_elapsed_seconds else None
        ),
        "drain_seconds": actual_elapsed_seconds - level["configured_duration_seconds"],
        "error_breakdown": dict(Counter(_error_label(r) for r in failures)),
        "max_in_flight": max_in_flight,
        "concurrency_achieved": (max_in_flight == level["parallelism"]) if max_in_flight is not None else None,
        "peak_cpu_percent": level.get("peak_cpu_percent"),
        "peak_rss_mb": level.get("peak_rss_mb"),
        "peak_open_fds": level.get("peak_open_fds"),
        "peak_event_loop_lag_ms": level.get("peak_event_loop_lag_ms"),
        "client_pressure_warning": _client_pressure_warning(level),
        "timeline": _bucket_timeline(records, level_start),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_cost_usd": total_cost_usd,
        "cost_per_1000_successes_usd": (
            total_cost_usd / len(successes) * 1000 if successes else None
        ),
        "output_tokens_per_second": (
            total_output_tokens / actual_elapsed_seconds if actual_elapsed_seconds else None
        ),
    }


def _summarize_partial(records: list[dict]) -> dict:
    """Summarizes partial results from an aborted level."""
    records = [r for r in records if r["phase"] == "measured"]
    successes = [r for r in records if r["success"]]
    failures = [r for r in records if not r["success"]]
    request_count = len(records)
    return {
        "completed_requests": request_count,
        "success_rate": len(successes) / request_count if request_count else None,
        "rate_limited_count": sum(1 for r in records if r["http_status"] == 429),
        "transport_error_count": sum(1 for r in records if r.get("error_scope") == "transport"),
        "error_breakdown": dict(Counter(_error_label(r) for r in failures)),
    }


def summarize_run(manifest: dict, raw: list[dict]) -> tuple[list[dict], list[dict]]:
    """Summarizes completed levels and collects aborted levels separately."""
    by_level_id: dict[int, list[dict]] = {}
    for r in raw:
        by_level_id.setdefault(r["level_id"], []).append(r)

    completed = []
    aborted = []
    for level in manifest["levels"]:
        if level.get("aborted"):
            partial = dict(level)
            partial["partial_stats"] = _summarize_partial(by_level_id.get(level["level_id"], []))
            aborted.append(partial)
        else:
            completed.append(summarize_level(level, by_level_id.get(level["level_id"], [])))

    completed.sort(key=lambda s: s["parallelism"])
    aborted.sort(key=lambda lvl: lvl["parallelism"])
    _add_scaling_efficiency(completed)
    return completed, aborted


def _add_scaling_efficiency(summaries: list[dict]) -> None:
    """Adds throughput scaling efficiency relative to the baseline level."""
    if not summaries:
        return
    baseline = next((s for s in summaries if s["parallelism"] >= 25), summaries[0])
    per_worker_rate = (
        baseline["successful_throughput_rps"] / baseline["parallelism"]
        if baseline["successful_throughput_rps"] is not None and baseline["parallelism"]
        else None
    )
    for s in summaries:
        if per_worker_rate is None or s["successful_throughput_rps"] is None:
            s["scaling_efficiency_pct"] = None
            continue
        ideal = per_worker_rate * s["parallelism"]
        s["scaling_efficiency_pct"] = (s["successful_throughput_rps"] / ideal * 100) if ideal else None


def _format_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _format_ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f}"


def _format_rps(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _format_bool(x: bool | None) -> str:
    return "n/a" if x is None else ("Yes" if x else "No")


def _format_usd(x: float | None, decimals: int = 4) -> str:
    return "n/a" if x is None else f"${x:.{decimals}f}"


def _render_scaling_chart_png_bytes(summaries: list[dict]) -> bytes:
    """Renders throughput scaling with an ideal-linear reference line."""
    parallelism = [s["parallelism"] for s in summaries]
    throughput = [s["successful_throughput_rps"] for s in summaries]

    baseline = next((s for s in summaries if s["parallelism"] >= 25), summaries[0])
    per_worker_rate = (
        baseline["successful_throughput_rps"] / baseline["parallelism"]
        if baseline["successful_throughput_rps"] is not None and baseline["parallelism"]
        else None
    )
    ideal = [per_worker_rate * p if per_worker_rate is not None else None for p in parallelism]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(parallelism, throughput, marker="o", label="Successful throughput (req/s)")
    if per_worker_rate is not None:
        ax.plot(
            parallelism, ideal, linestyle="--", color="gray",
            label=f"Ideal linear (from parallelism={baseline['parallelism']})",
        )
        for s, p, actual in zip(summaries, parallelism, throughput):
            if actual is not None and s["scaling_efficiency_pct"] is not None:
                ax.annotate(
                    f"{s['scaling_efficiency_pct']:.0f}%", (p, actual), textcoords="offset points",
                    xytext=(0, 8), fontsize=8, ha="center",
                )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parallelism (log scale)")
    ax.set_ylabel("Successful throughput (req/s, log scale)")
    ax.set_title("Performance scaling: throughput vs parallelism")
    ax.set_xticks(parallelism)
    ax.set_xticklabels([str(p) for p in parallelism])
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _render_latency_chart_png_bytes(summaries: list[dict]) -> bytes:
    """Renders successful-request latency percentiles by parallelism."""
    parallelism = [s["parallelism"] for s in summaries]
    p50 = [s["success_p50_latency_ms"] for s in summaries]
    p95 = [s["success_p95_latency_ms"] for s in summaries]
    p99 = [s["success_p99_latency_ms"] for s in summaries]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(parallelism, p50, marker="o", label="Successful P50 (ms)")
    ax.plot(parallelism, p95, marker="o", label="Successful P95 (ms)")
    ax.plot(parallelism, p99, marker="o", label="Successful P99 (ms)")
    ax.set_xscale("log")
    ax.set_xlabel("Parallelism (log scale)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency vs parallelism (successful requests only)")
    ax.set_xticks(parallelism)
    ax.set_xticklabels([str(p) for p in parallelism])
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _render_reliability_chart_png_bytes(summaries: list[dict]) -> bytes:
    """Renders provider and transport error rates by parallelism."""
    labels = [str(s["parallelism"]) for s in summaries]
    x = range(len(summaries))
    rate_limited_pct = [
        (s["rate_limited_count"] / s["request_count"] * 100) if s["request_count"] else 0
        for s in summaries
    ]
    transport_pct = [
        (s["transport_error_count"] / s["request_count"] * 100) if s["request_count"] else 0
        for s in summaries
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_width = 0.35
    ax.bar([i - bar_width / 2 for i in x], rate_limited_pct, bar_width, label="429 rate (%)")
    ax.bar([i + bar_width / 2 for i in x], transport_pct, bar_width, label="Transport error rate (%)")
    ax.set_xlabel("Parallelism")
    ax.set_ylabel("Percent of requests")
    ax.set_title("Provider and transport errors vs parallelism")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _render_resource_chart_png_bytes(summaries: list[dict]) -> bytes:
    """Renders benchmark client resource usage by parallelism."""
    parallelism = [s["parallelism"] for s in summaries]
    cpu = [s["peak_cpu_percent"] for s in summaries]
    lag = [s["peak_event_loop_lag_ms"] for s in summaries]
    fds = [s["peak_open_fds"] for s in summaries]

    fig, (ax_cpu, ax_lag, ax_fds) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    ax_cpu.plot(parallelism, cpu, marker="o", color="tab:red")
    ax_cpu.set_ylabel("Peak CPU%")
    ax_cpu.set_title("Resource usage vs parallelism")
    ax_cpu.grid(True, alpha=0.3)

    ax_lag.plot(parallelism, lag, marker="o", color="tab:orange")
    ax_lag.set_ylabel("Peak event-loop lag (ms)")
    ax_lag.grid(True, alpha=0.3)

    ax_fds.plot(parallelism, fds, marker="o", color="tab:blue")
    ax_fds.set_ylabel("Peak open FDs")
    ax_fds.set_xlabel("Parallelism (log scale)")
    ax_fds.set_xscale("log")
    ax_fds.set_xticks(parallelism)
    ax_fds.set_xticklabels([str(p) for p in parallelism])
    ax_fds.grid(True, alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


_TODO_PLACEHOLDER = "_TODO: fill in after reviewing the data above._"


def write_analysis(path: Path, manifest: dict, summaries: list[dict], aborted_levels: list[dict]) -> None:
    scaling_chart_b64 = base64.b64encode(_render_scaling_chart_png_bytes(summaries)).decode("ascii")
    latency_chart_b64 = base64.b64encode(_render_latency_chart_png_bytes(summaries)).decode("ascii")
    reliability_chart_b64 = base64.b64encode(_render_reliability_chart_png_bytes(summaries)).decode("ascii")
    resource_chart_b64 = base64.b64encode(_render_resource_chart_png_bytes(summaries)).decode("ascii")

    parallelism_str = ", ".join(str(p) for p in manifest["parallelism_levels"])

    lines = [
        f"## Experiment Summary",
        "",
        "### Configuration",
        "",
        f"- Model: {manifest['model']}",
        f"- Duration: {manifest['duration_seconds_per_level']:.0f} seconds per level",
        f"- Parallelism: {parallelism_str}",
        f"- Retries: {'enabled' if manifest['retries_enabled'] else 'disabled'}",
        f"- Total requests: {manifest['total_requests']:,}",
        f"- Total cost: ${manifest['total_estimated_cost_usd']:.2f}",
        "",
        "### Key Observations",
        "",
        _TODO_PLACEHOLDER,
    ]

    lines += [
        "",
        "## Throughput & Scaling",
        "",
        "The table below summarizes throughput as concurrency increased.",
        "",
        "Definitions:",
        "- Attempt rate = requests started per second",
        "- Successful throughput = successful requests completed per second",
        "- Drain time = additional time required to finish outstanding requests",
        "- Scaling efficiency = throughput relative to ideal linear scaling",
        "",
        "| Parallelism | Attempt Start Rate (req/s) | Successful Throughput (req/s) | Drain (s) "
        "| Scaling Efficiency |",
        "|---|---|---|---|---|",
    ]
    for s in summaries:
        efficiency = "n/a" if s["scaling_efficiency_pct"] is None else f"{s['scaling_efficiency_pct']:.0f}%"
        lines.append(
            f"| {s['parallelism']} | {_format_rps(s['attempt_start_rate_rps'])} | "
            f"{_format_rps(s['successful_throughput_rps'])} | {s['drain_seconds']:.1f} | {efficiency} |"
        )
    lines += [
        "",
        f"![Performance scaling: throughput vs parallelism](data:image/png;base64,{scaling_chart_b64})",
        "",
        "Conclusions:",
        "",
        _TODO_PLACEHOLDER,
    ]

    lines += [
        "",
        "## Latency",
        "",
        "The table below summarizes successful-request latency as concurrency increased (not blended "
        "with failed attempts, since a fast 429 rejection can otherwise mask real degradation).",
        "",
        "| Parallelism | Requests | Success Rate | Success P50 (ms) | Success P95 (ms) | Success P99 (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['parallelism']} | {s['request_count']} | {_format_pct(s['success_rate'])} | "
            f"{_format_ms(s['success_p50_latency_ms'])} | {_format_ms(s['success_p95_latency_ms'])} | "
            f"{_format_ms(s['success_p99_latency_ms'])} |"
        )
    lines += [
        "",
        f"![Latency vs parallelism](data:image/png;base64,{latency_chart_b64})",
        "",
        "Conclusions:",
        "",
        _TODO_PLACEHOLDER,
    ]

    lines += [
        "",
        "## Resource Usage",
        "",
        "Resource metrics help distinguish provider bottlenecks from limitations of the benchmark client.",
        "",
        "Definitions:",
        "- Max in-flight = highest number of concurrent outstanding API calls actually observed",
        "- Concurrency achieved = whether max in-flight reached the requested parallelism",
        "- Client pressure warning = peak CPU or event-loop lag was high enough that results may be "
        "client-influenced",
        "",
        "| Parallelism | Max In-Flight | Concurrency Achieved | Peak CPU% | Peak RSS (MB) | Peak Open FDs "
        "| Peak Event-Loop Lag (ms) | Client Pressure Warning? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        peak_lag = "n/a" if s["peak_event_loop_lag_ms"] is None else f"{s['peak_event_loop_lag_ms']:.1f}"
        peak_rss = "n/a" if s["peak_rss_mb"] is None else f"{s['peak_rss_mb']:.0f}"
        lines.append(
            f"| {s['parallelism']} | {s['max_in_flight'] if s['max_in_flight'] is not None else 'n/a'} | "
            f"{_format_bool(s['concurrency_achieved'])} | "
            f"{s['peak_cpu_percent'] if s['peak_cpu_percent'] is not None else 'n/a'} | {peak_rss} | "
            f"{s['peak_open_fds'] if s['peak_open_fds'] is not None else 'n/a'} | "
            f"{peak_lag} | {_format_bool(s['client_pressure_warning'])} |"
        )
    lines += [
        "",
        f"![Resource usage vs parallelism](data:image/png;base64,{resource_chart_b64})",
        "",
        "Conclusions:",
        "",
        _TODO_PLACEHOLDER,
    ]

    not_achieved = [s["parallelism"] for s in summaries if s["concurrency_achieved"] is False]
    if not_achieved:
        lines += [
            "",
            f"**Note:** level(s) {', '.join(str(p) for p in not_achieved)} never actually reached their "
            "requested concurrency.",
        ]

    lines += [
        "",
        "## Cost & Token Usage",
        "",
        "How much useful model output this configuration produces, and at what cost.",
        "",
        "| Parallelism | Total Input Tokens | Total Output Tokens | Total Cost | Cost per 1000 Successes "
        "| Output Tokens/sec |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        output_tps = "n/a" if s["output_tokens_per_second"] is None else f"{s['output_tokens_per_second']:.1f}"
        lines.append(
            f"| {s['parallelism']} | {s['total_input_tokens']} | {s['total_output_tokens']} | "
            f"{_format_usd(s['total_cost_usd'])} | {_format_usd(s['cost_per_1000_successes_usd'], 2)} | "
            f"{output_tps} |"
        )

    lines += ["", "Conclusions:", "", _TODO_PLACEHOLDER]

    lines += [
        "",
        "## Errors",
        "",
        "The chart and per-level breakdown below show when and how failures began to appear.",
        "",
        f"![Provider and transport errors vs parallelism](data:image/png;base64,{reliability_chart_b64})",
        "",
    ]
    for s in summaries:
        lines.append(f"**Parallelism {s['parallelism']}**")
        if not s["error_breakdown"]:
            lines.append("- No errors")
            lines.append("")
            continue
        if s["first_failure_class"] is not None:
            lines.append(
                f"- Operated cleanly for {s['time_to_first_failure_seconds']:.1f}s before its first "
                f"failure ({s['first_failure_class']}, {s['first_failure_scope']} scope)"
            )
        for label, count in sorted(s["error_breakdown"].items(), key=lambda kv: -kv[1]):
            lines.append(f"- {label}: {count}")
        lines.append("")
    lines += ["Conclusions:", "", _TODO_PLACEHOLDER]

    pressure_warned_list = [s["parallelism"] for s in summaries if s["client_pressure_warning"]]
    if pressure_warned_list:
        lines += [
            "",
            f"**Note:** level(s) {', '.join(str(p) for p in pressure_warned_list)} had elevated peak "
            "CPU%/event-loop lag; their error/latency numbers may be partially client-influenced (see "
            "Resource Usage).",
        ]

    with_errors = [s for s in summaries if s["error_rate"]]
    if with_errors:
        lines += [
            "",
            "## Timelines",
            "",
            f"Requests bucketed into {TIMELINE_BUCKET_SECONDS:.0f}s windows by time since the level "
            "started. Collapsed by default -- expand a level to see the window-by-window breakdown.",
        ]
        for s in with_errors:
            lines += [
                "",
                f"**Observation:** {_TODO_PLACEHOLDER}",
                "",
                "<details>",
                f"<summary>Parallelism {s['parallelism']} timeline</summary>",
                "",
                "| Window | Successes | Success Throughput (req/s) | 429s | Transport Errors "
                "| Success P95 (ms) |",
                "|---|---|---|---|---|---|",
            ]
            for b in s["timeline"]:
                lines.append(
                    f"| {b['window_start_seconds']:.0f}-{b['window_end_seconds']:.0f}s | "
                    f"{b['successful_requests']} | {_format_rps(b['successful_throughput_rps'])} | "
                    f"{b['rate_limited_count']} | {b['transport_error_count']} | "
                    f"{_format_ms(b['success_p95_latency_ms'])} |"
                )
            lines += ["", "</details>"]

    if aborted_levels:
        lines += ["", "## Aborted Levels"]
        for lvl in aborted_levels:
            lines += [
                f"\nParallelism {lvl['parallelism']}",
                f"- {lvl['error_class']}: {lvl['error_message']}",
                f"- Requests attempted before aborting: {lvl.get('requests_attempted', 'n/a')}",
                f"- Max in-flight before aborting: {lvl.get('max_in_flight', 'n/a')}",
                f"- Elapsed before aborting: {lvl.get('actual_elapsed_seconds', 'n/a')}s "
                f"(of {lvl.get('configured_duration_seconds', 'n/a')}s configured)",
            ]
            partial = lvl.get("partial_stats") or {}
            lines += [
                "",
                "**Partial results before abort** (real per-request data from before the crash -- "
                "these requests still happened and are worth keeping):",
                f"- Completed requests: {partial.get('completed_requests', 'n/a')}",
                f"- Success rate: {_format_pct(partial.get('success_rate'))}",
                f"- 429s: {partial.get('rate_limited_count', 'n/a')}",
                f"- Transport failures: {partial.get('transport_error_count', 'n/a')}",
            ]
            if partial.get("error_breakdown"):
                lines.append("- Error breakdown:")
                for label, count in sorted(partial["error_breakdown"].items(), key=lambda kv: -kv[1]):
                    lines.append(f"  - {label}: {count}")

    path.write_text("\n".join(lines) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", required=True,
        help='Results directory to analyze -- either a full path or a bare experiment name under '
             f'{RESULTS_ROOT} (e.g. "exp1_parallelism" or "exp2_retries")',
    )
    parser.add_argument("--run-id", default=None, help="Run to analyze; defaults to the most recent run")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    results_dir = resolve_results_dir(args.results_dir)
    run_id = args.run_id or find_latest_run_id(results_dir)
    manifest, raw = load_run(results_dir, run_id)
    summaries, aborted_levels = summarize_run(manifest, raw)

    run_dir = results_dir / run_id
    analysis_path = run_dir / f"{run_id}-analysis.md"
    write_analysis(analysis_path, manifest, summaries, aborted_levels)
    print(f"Wrote {analysis_path}")


if __name__ == "__main__":
    main()
