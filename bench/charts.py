"""Charts, generated from run files.

Nothing here reads a hand-entered number: point `render_all` at the JSONL and
every figure in the write-up regenerates. Matplotlib only, no seaborn, so the
dependency footprint stays at one library.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display in CI or over SSH
import matplotlib.pyplot as plt

from bench.analyze import _P99_MIN_SAMPLES, summarize_file
from bench.record import read_run

_OK = "#1f77b4"
_BAD = "#d62728"
_ALT = "#ff7f0e"
_MUTED = "#7f7f7f"


def _label_number(label: str, prefix: str) -> float | None:
    """Pull the number following `prefix` out of a run label, if present."""
    match = re.search(rf"{prefix}(-?\d+(?:\.\d+)?)", label)
    return float(match.group(1)) if match else None


def _finish(fig, out: Path) -> Path:
    """Lay out, save and close a figure. Returns the path written."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def sweep_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Concurrency sweep: goodput, both error rates, and latency percentiles.

    The middle panel is the point of the whole exercise — plotting the
    offered-attempt error rate and the delivered failure rate on the same axes
    makes the gap between "what the service did" and "what the caller saw"
    impossible to miss, and that gap *is* the retry layer's value.
    """
    summaries = [summarize_file(p) for p in paths]
    points = sorted(
        ((_label_number(s.label, "c") or 0, s) for s in summaries), key=lambda kv: kv[0]
    )
    if len(points) < 2:
        return None

    xs = [x for x, _ in points]
    sums = [s for _, s in points]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(xs, [s.goodput_rps for s in sums], "o-", color=_OK)
    axes[0].set_title("Goodput vs concurrency")
    axes[0].set_xlabel("closed-loop concurrency")
    axes[0].set_ylabel("successful answers / s")

    axes[1].plot(
        xs,
        [s.offered_attempt_error_rate * 100 for s in sums],
        "o-",
        color=_BAD,
        label="offered-attempt error rate",
    )
    axes[1].plot(
        xs,
        [s.delivered_failure_rate * 100 for s in sums],
        "s--",
        color=_OK,
        label="delivered failure rate",
    )
    axes[1].plot(
        xs,
        [s.throttle_rate * 100 for s in sums],
        "^:",
        color=_ALT,
        label="429 rate",
    )
    # Only claim the two rates diverge when they actually do. On a run with no
    # throttling this panel is three flat zeros, and keeping the assertive title
    # over it would be the chart making an argument the data does not support.
    worst = max(
        max(s.offered_attempt_error_rate for s in sums),
        max(s.delivered_failure_rate for s in sums),
    )
    if worst == 0:
        axes[1].set_title("No errors at any concurrency")
        axes[1].text(
            0.5,
            0.5,
            f"0 failed attempts across\n{sum(s.requests for s in sums)} requests",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color=_MUTED,
        )
        axes[1].set_ylim(0, 1)
    else:
        axes[1].set_title("The two error rates are not the same number")
        axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("closed-loop concurrency")
    axes[1].set_ylabel("% of attempts / requests")
    axes[1].legend(fontsize=8)

    for key, style, color in (("p50", "o-", _OK), ("p95", "s--", _ALT)):
        axes[2].plot(
            xs, [s.latency.get(key, math.nan) for s in sums], style, color=color, label=key
        )

    # p99 only where the sample supports one. At n=100 a nearest-rank p99 is the
    # second-largest observation, so plotting it for every cell put exactly the
    # false precision into the figure that the table beside it suppresses — and
    # a chart is the part a reader believes without checking. 10 of the 14 sweep
    # cells in the committed archive fall below the threshold.
    qualifying = [(x, s) for x, s in points if int(s.latency.get("n", 0)) >= _P99_MIN_SAMPLES]
    if qualifying:
        axes[2].plot(
            [x for x, _ in qualifying],
            [s.latency.get("p99", math.nan) for _, s in qualifying],
            "^:",
            color=_BAD,
            label=f"p99 (n≥{_P99_MIN_SAMPLES} only)",
        )
    skipped = len(points) - len(qualifying)
    if skipped:
        # Bottom-left: the legend sits top-left on this panel.
        axes[2].text(
            0.02,
            0.03,
            f"p99 omitted for {skipped} cell(s): n < {_P99_MIN_SAMPLES}",
            transform=axes[2].transAxes,
            fontsize=7,
            color=_MUTED,
            va="bottom",
        )
    axes[2].set_title("Latency percentiles vs concurrency")
    axes[2].set_xlabel("closed-loop concurrency")
    axes[2].set_ylabel("seconds")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)

    return _finish(fig, out)


def thinking_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Thinking budget vs latency, reasoning share, and cost per answer."""
    summaries = [summarize_file(p) for p in paths]
    if len(summaries) < 2:
        return None

    def budget_of(label: str) -> float:
        if "dynamic" in label:
            return -1
        return _label_number(label, "think2-") or _label_number(label, "think-") or 0

    points = sorted(((budget_of(s.label), s) for s in summaries), key=lambda kv: kv[0])
    labels = ["dynamic" if b < 0 else str(int(b)) for b, _ in points]
    sums = [s for _, s in points]
    idx = range(len(points))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].bar(idx, [s.latency.get("p50", math.nan) for s in sums], color=_OK, label="p50")
    axes[0].bar(
        idx, [s.latency.get("p95", math.nan) for s in sums], color=_ALT, alpha=0.5, label="p95"
    )
    axes[0].set_title("Latency vs thinking budget")
    axes[0].set_ylabel("seconds")
    axes[0].legend(fontsize=8)

    axes[1].bar(idx, [s.reasoning_share * 100 for s in sums], color=_MUTED)
    axes[1].set_title("Reasoning share of billable output")
    axes[1].set_ylabel("% of output tokens")

    axes[2].bar(idx, [s.cost_per_success_usd * 1000 for s in sums], color=_BAD)
    axes[2].set_title("Cost per 1000 successful answers")
    axes[2].set_ylabel("USD")

    for ax in axes:
        ax.set_xticks(list(idx))
        ax.set_xticklabels(labels)
        ax.set_xlabel("thinking_budget")
        ax.grid(alpha=0.3, axis="y")

    return _finish(fig, out)


def reasoning_latency_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Latency against reasoning tokens, per request.

    This is the chart that turns "the p99 is mysteriously 30s even at
    concurrency 1" into a measured cause rather than an anomaly.
    """
    xs: list[float] = []
    ys: list[float] = []
    for path in paths:
        _, records, _ = read_run(path)
        for record in records:
            if record.succeeded and record.retry_count == 0:
                xs.append(record.reasoning_tokens)
                ys.append(record.latency_s)
    if len(xs) < 5:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(xs, ys, s=14, alpha=0.45, color=_OK, edgecolors="none")

    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx > 0:
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sxx
        intercept = mean_y - slope * mean_x
        x0, x1 = min(xs), max(xs)
        ax.plot(
            [x0, x1],
            [intercept + slope * x0, intercept + slope * x1],
            color=_BAD,
            lw=2,
            label=f"{slope * 1000:.2f}s per 1k reasoning tokens",
        )
        ax.legend(fontsize=9)

    # Deliberately not "latency is a function of reasoning tokens": this is a
    # pooled fit across deliberately-different budgets, so its r is inflated by
    # between-condition separation. Within a fixed 512-token budget the same
    # relationship has r=0.33. The slope is the robust part; the correlation is
    # not, and the title should not imply otherwise.
    ax.set_title("Latency scales with generated tokens (pooled across budgets)")
    ax.set_xlabel("reasoning (thinking) tokens")
    ax.set_ylabel("end-to-end latency (s), no-retry requests only")
    ax.grid(alpha=0.3)
    return _finish(fig, out)


def limiter_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Concurrency limit and in-flight over time, from probe samples."""
    series: list[tuple[str, list[float], list[float], list[float]]] = []
    for path in paths:
        meta, _, samples = read_run(path)
        if not samples:
            continue
        t0 = samples[0]["at"]
        series.append(
            (
                meta.get("label", getattr(path, "label", None) or Path(str(path)).stem),
                [s["at"] - t0 for s in samples],
                [s.get("concurrency_limit") or 0 for s in samples],
                [s.get("in_flight") or 0 for s in samples],
            )
        )
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for label, ts, limits, in_flight in series:
        ax.plot(ts, limits, lw=2, label=f"{label}: limit")
        ax.plot(ts, in_flight, lw=1, alpha=0.45, ls="--", label=f"{label}: in flight")
    ax.set_title("Admission control over time")
    ax.set_xlabel("seconds into run")
    ax.set_ylabel("concurrent requests")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _finish(fig, out)


def open_loop_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Open-loop backlog over time: arrival delay *and* limiter wait.

    Both series are needed, and plotting only the first is misleading.
    `queue_delay_s` is stamped before the request blocks on the limiter, so under
    saturation it stays near zero while work genuinely backs up — a chart of it
    alone shows a reassuring flat line at exactly the moment the system is in
    trouble. `admission_wait_s` is the series that moves.
    """
    fig, ax = plt.subplots(figsize=(9, 4.6))
    plotted = False
    for path in paths:
        meta, records, _ = read_run(path)
        points = [(r.started_at, r.queue_delay_s) for r in records if r.queue_delay_s is not None]
        if len(points) < 5:
            continue
        t0 = min(t for t, _ in points)
        label = meta.get("label", getattr(path, "label", None) or Path(str(path)).stem)
        ax.plot(
            [t - t0 for t, _ in points],
            [d for _, d in points],
            ".",
            ms=3,
            alpha=0.6,
            label=f"{label}: arrival delay",
        )
        waits = [(r.started_at, r.admission_wait_s) for r in records if r.admission_wait_s]
        if waits:
            ax.plot(
                [t - t0 for t, _ in waits],
                [w for _, w in waits],
                "x",
                ms=4,
                alpha=0.7,
                label=f"{label}: limiter wait",
            )
        plotted = True
    if not plotted:
        return None

    ax.set_title("Open-loop backlog: arrival delay and limiter wait")
    ax.set_xlabel("seconds into run")
    ax.set_ylabel("seconds")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _finish(fig, out)


def client_health_chart(paths: Sequence[Path], out: Path) -> Path | None:
    """Event-loop lag and open file descriptors.

    Present so the capacity claims can be defended: if these are flat, the
    plateau we measured belongs to the service and not to this laptop.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    plotted = False
    for path in paths:
        meta, _, samples = read_run(path)
        if not samples:
            continue
        t0 = samples[0]["at"]
        ts = [s["at"] - t0 for s in samples]
        label = meta.get("label", getattr(path, "label", None) or Path(str(path)).stem)
        axes[0].plot(ts, [s.get("event_loop_lag_s", 0) * 1000 for s in samples], lw=1, label=label)
        fds = [s.get("open_fds") for s in samples]
        if any(f is not None for f in fds):
            axes[1].plot(ts, [f or 0 for f in fds], lw=1, label=label)
        limit = next((s.get("fd_limit") for s in samples if s.get("fd_limit")), None)
        if limit:
            axes[1].axhline(limit, color=_BAD, ls="--", lw=1)
        plotted = True
    if not plotted:
        return None

    axes[0].set_title("Event loop lag (client saturation)")
    axes[0].set_ylabel("ms")
    axes[1].set_title("Open file descriptors (dashed = soft limit)")
    axes[1].set_ylabel("fds")
    for ax in axes:
        ax.set_xlabel("seconds into run")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    return _finish(fig, out)


def render_all(sources: Iterable[Any], out_dir: Path) -> list[Path]:
    """Generate whichever charts the supplied runs can support.

    `sources` are `bench.archive.RunRef`s or paths; either way the run's
    filename is what the prefix matchers key off.
    """
    refs = [s if hasattr(s, "name") else Path(s) for s in sources]
    out_dir = Path(out_dir)

    def matching(prefix: str) -> list[Any]:
        return [r for r in refs if Path(str(getattr(r, "name", r))).name.startswith(prefix)]

    written: list[Path] = []
    candidates = [
        (sweep_chart, matching("sweep-"), "sweep.png"),
        # The warm-client re-run is charted separately rather than merged: it is
        # a different experiment (shared pool, >=100 samples per level), and
        # overlaying it on the original would imply they are comparable points
        # on one curve when the whole point is that they are not.
        (sweep_chart, matching("warmsweep-"), "sweep_warm.png"),
        (thinking_chart, matching("think-"), "thinking.png"),
        (thinking_chart, matching("think2-"), "thinking_isolated.png"),
        (reasoning_latency_chart, matching("think2-"), "reasoning_latency.png"),
        (limiter_chart, matching("limiter-"), "limiter.png"),
        (open_loop_chart, matching("open-"), "open_loop.png"),
        (client_health_chart, refs, "client_health.png"),
    ]
    for fn, inputs, name in candidates:
        if not inputs:
            continue
        result = fn(inputs, out_dir / name)
        if result is not None:
            written.append(result)
    return written
