"""Figures for a run.

Small multiples rather than dual axes. Requests/sec, CPU and loop lag have
nothing to do with one another numerically, and putting two scales on one pair
of axes invites reading a crossing as meaningful when it is an artefact of the
scaling. Each measure gets its own panel on a shared time axis instead.

Colours come from the reference categorical palette, used in its documented
slot order -- that ordering is the colourblind-safety mechanism, not a
cosmetic choice, so hues are never cycled or reassigned by rank. Every figure
here is accompanied by the printed table in ``analyze.py``, which is what
satisfies the relief rule for the lower-contrast slots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # no display; we only ever write files
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Reference palette, light mode, in documented slot order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e3e2df"

#: Status palette, reserved -- never reused as "series 5".
STATUS = {
    "complete": "#1baf7a",
    "clipped": "#eda100",
    "throttled": "#eb6834",
    "prompt_blocked": "#e34948",
    "content_refused": "#e34948",
    "upstream_fault": "#e34948",
    "link_fault": "#e34948",
    "deadline_exceeded": "#e34948",
    "void": "#52514e",
    "credential_fault": "#e34948",
    "malformed_request": "#e34948",
}


def _style(ax: Any, *, title: str, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
    ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=8)
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _figure(rows: int, cols: int, height: float) -> tuple[Any, Any]:
    fig, axes = plt.subplots(rows, cols, figsize=(11, height), constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    return path


def timeseries(samples: Sequence[Mapping[str, Any]], out: Path, *, title: str) -> Path:
    """Six panels on one time axis: rate, tokens, concurrency, CPU, lag, disk."""
    t = [s["t_s"] for s in samples]

    def col(name: str) -> list[float]:
        return [(s.get(name) if s.get(name) is not None else float("nan")) for s in samples]

    fig, axes = _figure(3, 2, 8.5)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")

    ax = axes[0][0]
    ax.plot(t, col("requests_per_s"), color=SERIES[0], linewidth=2)
    _style(ax, title="Requests completed per second", ylabel="req/s")

    # Tokens in and out share a unit, so they belong on one pair of axes.
    ax = axes[0][1]
    ax.plot(t, col("output_tokens_per_s"), color=SERIES[1], linewidth=2, label="output (billed)")
    ax.plot(t, col("input_tokens_per_s"), color=SERIES[0], linewidth=2, label="input")
    _style(ax, title="Tokens per second", ylabel="tokens/s")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    ax = axes[1][0]
    ax.plot(t, col("in_flight"), color=SERIES[2], linewidth=2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _style(ax, title="Requests in flight", ylabel="count")

    ax = axes[1][1]
    ax.plot(t, col("cpu_percent"), color=SERIES[3], linewidth=2)
    _style(ax, title="Process CPU", ylabel="%")

    ax = axes[2][0]
    lags = col("loop_lag_ms")
    peak = max((v for v in lags if v == v), default=0.0)
    ax.plot(t, lags, color=SERIES[4], linewidth=2)
    if peak > 50:
        # Only once the range genuinely spans orders of magnitude. Applied to a
        # healthy run whose lag never leaves the sub-millisecond band, symlog
        # renders 0.3ms as "3.4 x 10^-1" and invents a negative floor, which a
        # duration cannot have.
        ax.set_yscale("symlog", linthresh=1)
    else:
        ax.set_ylim(bottom=0)
    _style(ax, title=f"Event loop lag — peak {peak:.2f}ms  (high = we are the constraint)",
           ylabel="ms", xlabel="seconds into run")

    ax = axes[2][1]
    ax.plot(t, col("disk_write_kb_s"), color=SERIES[1], linewidth=2, label="write")
    ax.plot(t, col("disk_read_kb_s"), color=SERIES[0], linewidth=2, label="read")
    _style(ax, title="Process disk IO", ylabel="KB/s", xlabel="seconds into run")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    return _save(fig, out)


def latency(observations: Sequence[Mapping[str, Any]], out: Path, *, title: str) -> Path:
    """Distribution of per-request time, and what each request cost."""
    fig, axes = _figure(1, 2, 3.4)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")

    def histogram(ax: Any, values: list[float], colour: str, panel: str,
                  unit: str, marker: str) -> None:
        if not values:
            _style(ax, title=panel, ylabel="requests", xlabel=unit)
            return
        ax.hist(values, bins=min(30, max(5, len(values) // 3)),
                color=colour, edgecolor=SURFACE, linewidth=1)
        midpoint = sorted(values)[len(values) // 2]
        ax.axvline(midpoint, color=INK_MUTED, linewidth=1.5, linestyle="--")
        # One direct label, not a number on every bar.
        ax.annotate(f"{marker} {midpoint:,.0f}", (midpoint, ax.get_ylim()[1] * 0.9),
                    color=INK_MUTED, fontsize=8, ha="left",
                    xytext=(6, 0), textcoords="offset points")
        _style(ax, title=panel, ylabel="requests", xlabel=unit)

    histogram(
        axes[0],
        [o["elapsed_ms"] for o in observations if o.get("elapsed_ms") is not None],
        SERIES[0], "Per-request latency", "ms", "p50",
    )
    histogram(
        axes[1],
        [o["billed_output_tokens"] for o in observations
         if o.get("billed_output_tokens") is not None],
        SERIES[2], "Billed output tokens per request", "tokens", "p50",
    )
    return _save(fig, out)


def breakdown(shares: Mapping[str, float], dispositions: Mapping[str, int],
              out: Path, *, title: str) -> Path:
    """Where request-seconds went, and how requests resolved."""
    fig, axes = _figure(1, 2, 3.2)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")

    labels = [
        ("waiting on Vertex", "waiting_upstream_ms", SERIES[0]),
        ("queued for a worker", "queued_for_worker_ms", SERIES[1]),
        ("held by our budget", "gated_by_budget_ms", SERIES[2]),
        ("writing results", "writing_ms", SERIES[3]),
        ("decoding", "decoding_ms", SERIES[4]),
        ("other overhead", "other_overhead_ms", SERIES[5]),
    ]
    ax = axes[0]
    left = 0.0
    for label, key, colour in labels:
        value = shares.get(key, 0.0) * 100
        if value <= 0:
            continue
        # 2px surface gap between segments, per the mark spec.
        ax.barh([0], [value], left=left, color=colour, height=0.5,
                edgecolor=SURFACE, linewidth=2, label=f"{label}  {value:.1f}%")
        if value >= 8:  # direct-label only where it fits
            ax.text(left + value / 2, 0, f"{value:.0f}%", ha="center", va="center",
                    color=SURFACE, fontsize=9, fontweight="bold")
        left += value
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    _style(ax, title="Where request-seconds went", ylabel="", xlabel="% of total")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED,
              loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)

    ax = axes[1]
    items = sorted(dispositions.items(), key=lambda kv: -kv[1])
    names = [k for k, _ in items]
    values = [v for _, v in items]
    colours = [STATUS.get(n, INK_MUTED) for n in names]
    bars = ax.barh(names[::-1], values[::-1], color=colours[::-1], height=0.6)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value}",
                va="center", color=INK_MUTED, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style(ax, title="How requests resolved", ylabel="", xlabel="requests")
    ax.margins(x=0.15)

    return _save(fig, out)


def grouped_latency(groups: Mapping[str, Mapping[str, Any]], out: Path,
                    *, title: str, dimension: str) -> Path:
    """p50/p95 and cost per group -- which prompt shape is slow or expensive."""
    names = list(groups)
    if not names:
        return out

    fig, axes = _figure(1, 2, 3.2)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")

    y = range(len(names))
    ax = axes[0]
    # Adjacent bars carry a 2px surface gap, same as stacked segments.
    ax.barh([i + 0.2 for i in y], [groups[n]["p95_ms"] for n in names],
            height=0.36, color=SERIES[1], edgecolor=SURFACE, linewidth=2, label="p95")
    ax.barh([i - 0.2 for i in y], [groups[n]["p50_ms"] for n in names],
            height=0.36, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="p50")
    ax.set_yticks(list(y), names, fontsize=8)
    _style(ax, title="Latency", ylabel="", xlabel="ms")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="lower right")

    ax = axes[1]
    ax.barh(list(y), [groups[n]["mean_billed_tokens"] for n in names],
            height=0.5, color=SERIES[2], edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), names, fontsize=8)
    for i, name in enumerate(names):
        value = groups[name]["mean_billed_tokens"]
        ax.text(value, i, f" {value:.0f}", va="center", color=INK_MUTED, fontsize=9)
    _style(ax, title="Mean billed output tokens", ylabel="", xlabel="tokens")
    ax.margins(x=0.15)

    fig.text(0.01, 0.01, f"grouped by {dimension}", color=INK_MUTED, fontsize=8)
    return _save(fig, out)


__all__ = ["breakdown", "grouped_latency", "latency", "timeseries"]


# -- sweep comparison ----------------------------------------------------


def _levels_axis(ax: Any, levels: Sequence[Mapping[str, Any]]) -> list[int]:
    """Log x axis labelled with the actual levels, not decade ticks."""
    xs = [level["concurrency"] for level in levels]
    ax.set_xscale("log")
    ax.set_xticks(xs)
    # Rotated: on a log axis 500/750/1000 sit close enough to run together.
    ax.set_xticklabels([str(x) for x in xs], fontsize=7, rotation=45, ha="right")
    ax.minorticks_off()
    return xs


def sweep_overview(levels: Sequence[Mapping[str, Any]], out: Path) -> Path:
    """Six panels against concurrency. Separate axes, never two scales on one.

    The panels are ordered to be read as an argument: throughput stops rising,
    latency takes off, and CPU and loop lag say whose fault that is.
    """
    fig, axes = _figure(3, 2, 9.0)
    fig.suptitle(
        "Concurrency sweep — where throughput stops and what starts costing",
        color=INK, fontsize=12, x=0.01, ha="left",
    )

    def col(name: str) -> list[float]:
        return [level[name] for level in levels]

    healthy = [l for l in levels if not l.get("degraded")]
    marker = max(healthy, key=lambda l: l["concurrency"]) if healthy else levels[0]

    ax = axes[0][0]
    xs = _levels_axis(ax, levels)
    ax.plot(xs, col("throughput_rps"), color=SERIES[0], linewidth=2, marker="o",
            markersize=5, label="sustained")
    ax.plot(xs, col("peak_rps"), color=SERIES[1], linewidth=2, marker="o",
            markersize=5, linestyle="--", label="peak instantaneous")
    # The last level that had not degraded -- not the fastest, which paid
    # several times the latency for the same work.
    ax.axvline(marker["concurrency"], color=INK_MUTED, linewidth=1, linestyle=":")
    ax.annotate(
        f"last healthy: {marker['concurrency']}\n{marker['throughput_rps']:.0f} req/s",
        (marker["concurrency"], marker["throughput_rps"]), color=INK_MUTED,
        fontsize=8, xytext=(-58, 14), textcoords="offset points",
    )
    # Degraded levels shaded, so the healthy band is visible at a glance.
    degraded = [level["concurrency"] for level in levels if level.get("degraded")]
    if degraded:
        ax.axvspan(min(degraded) * 0.85, max(degraded) * 1.15,
                   color=STATUS["clipped"], alpha=0.10, zorder=0)
    _style(ax, title="Throughput", ylabel="requests/second")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    # p50/p95/p99 share a unit, so one panel is correct here.
    ax = axes[0][1]
    xs = _levels_axis(ax, levels)
    for name, label, colour in (("p50_ms", "p50", SERIES[0]),
                                ("p95_ms", "p95", SERIES[1]),
                                ("p99_ms", "p99", SERIES[4])):
        ax.plot(xs, col(name), color=colour, linewidth=2, marker="o",
                markersize=5, label=label)
    ax.set_yscale("log")
    _style(ax, title="End-to-end latency", ylabel="ms (log)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    ax = axes[1][0]
    xs = _levels_axis(ax, levels)
    ax.plot(xs, col("cpu_max"), color=SERIES[3], linewidth=2, marker="o", markersize=5)
    # One core is the budget for Python work: the GIL means a second core
    # cannot help, so this line is the wall rather than a milestone.
    ax.axhline(100, color=STATUS["prompt_blocked"], linewidth=1.5, linestyle="--")
    ax.annotate("one core — the GIL ceiling", (xs[0], 100), color=INK_MUTED,
                fontsize=8, xytext=(2, 4), textcoords="offset points")
    _style(ax, title="Peak process CPU", ylabel="%")

    ax = axes[1][1]
    xs = _levels_axis(ax, levels)
    ax.plot(xs, col("loop_lag_max_ms"), color=SERIES[4], linewidth=2, marker="o",
            markersize=5)
    ax.axhline(250, color=STATUS["clipped"], linewidth=1.5, linestyle="--")
    ax.annotate("250ms warn threshold", (xs[0], 250), color=INK_MUTED, fontsize=8,
                xytext=(2, 4), textcoords="offset points")
    ax.set_yscale("symlog", linthresh=1)
    # symlog renders a negative half by default, which a duration cannot have.
    ax.set_ylim(bottom=0)
    _style(ax, title="Peak event loop lag  (high = we are the constraint)",
           ylabel="ms (symlog)")

    ax = axes[2][0]
    xs = _levels_axis(ax, levels)
    ax.plot(xs, col("peak_out_tok_s"), color=SERIES[2], linewidth=2, marker="o",
            markersize=5)
    _style(ax, title="Peak billed output tokens/second", ylabel="tokens/s",
           xlabel="configured concurrency")

    # Where the time went, as a share, stacked per level.
    ax = axes[2][1]
    bottom = [0.0] * len(levels)
    for key, label, colour in (("share_upstream", "waiting on Vertex", SERIES[0]),
                               ("share_queued", "queued for a worker", SERIES[1]),
                               ("share_gated", "held by our budget", SERIES[2])):
        values = [level[key] * 100 for level in levels]
        ax.bar(range(len(levels)), values, bottom=bottom, color=colour,
               edgecolor=SURFACE, linewidth=2, label=label, width=0.7)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_xticks(range(len(levels)),
                  [str(level["concurrency"]) for level in levels], fontsize=7)
    ax.set_ylim(0, 100)
    _style(ax, title="Where request-seconds went", ylabel="% of total",
           xlabel="configured concurrency")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED,
              loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)

    return _save(fig, out)


def sweep_outcomes(levels: Sequence[Mapping[str, Any]], out: Path) -> Path:
    """How requests resolved at each level, and what memory cost."""
    fig, axes = _figure(1, 2, 3.6)
    fig.suptitle("Concurrency sweep — outcomes", color=INK, fontsize=12,
                 x=0.01, ha="left")

    names = sorted({d for level in levels for d in level["dispositions"]},
                   key=lambda d: (d != "complete", d))
    ax = axes[0]
    bottom = [0.0] * len(levels)
    for disposition in names:
        values = [
            level["dispositions"].get(disposition, 0) / max(1, level["requests"]) * 100
            for level in levels
        ]
        ax.bar(range(len(levels)), values, bottom=bottom,
               color=STATUS.get(disposition, INK_MUTED), edgecolor=SURFACE,
               linewidth=2, label=disposition, width=0.7)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_xticks(range(len(levels)),
                  [str(level["concurrency"]) for level in levels], fontsize=7)
    ax.set_ylim(0, 100)
    _style(ax, title="Dispositions", ylabel="% of requests",
           xlabel="configured concurrency")
    # Below the plot: at ~100% complete the bars fill the panel and a legend
    # inside them sits on top of the data.
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED,
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)

    ax = axes[1]
    xs = _levels_axis(ax, levels)
    ax.plot(xs, [level["rss_max_mb"] for level in levels], color=SERIES[2],
            linewidth=2, marker="o", markersize=5)
    _style(ax, title="Peak resident memory", ylabel="MB",
           xlabel="configured concurrency")

    return _save(fig, out)


__all__ = __all__ + ["sweep_outcomes", "sweep_overview"]


def sweep_ab(a_levels: Sequence[Mapping[str, Any]], b_levels: Sequence[Mapping[str, Any]],
             out: Path, *, a_label: str, b_label: str) -> Path:
    """Two sweeps side by side, plus the control that says whether to believe it.

    The bottom-left panel is the important one: at concurrency 1 the client is
    doing essentially nothing, so any difference there is the vendor moving
    between campaigns rather than anything we changed.
    """
    fig, axes = _figure(2, 2, 6.6)
    fig.suptitle(f"{a_label} vs {b_label}", color=INK, fontsize=12, x=0.01, ha="left")

    xs = [l["concurrency"] for l in a_levels]

    def panel(ax, key, title, ylabel, log=False):
        _levels_axis(ax, a_levels)
        ax.plot(xs, [l[key] for l in a_levels], color=SERIES[0], linewidth=2,
                marker="o", markersize=5, label=a_label)
        ax.plot(xs, [l[key] for l in b_levels], color=SERIES[1], linewidth=2,
                marker="o", markersize=5, label=b_label)
        if log:
            ax.set_yscale("log")
        _style(ax, title=title, ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    panel(axes[0][0], "throughput_rps", "Throughput", "requests/second")
    panel(axes[0][1], "upstream_p50_ms", "Upstream p50 — the vendor's half",
          "ms (log)", log=True)

    # Ratio against the concurrency-1 control, which isolates campaign drift.
    ax = axes[1][0]
    _levels_axis(ax, a_levels)
    drift = b_levels[0]["upstream_p50_ms"] / max(a_levels[0]["upstream_p50_ms"], 1)
    ratios = [b["upstream_p50_ms"] / max(a["upstream_p50_ms"], 1)
              for a, b in zip(a_levels, b_levels)]
    ax.plot(xs, ratios, color=SERIES[4], linewidth=2, marker="o", markersize=5)
    ax.axhline(1.0, color=GRID, linewidth=1.5)
    ax.axhline(drift, color=STATUS["clipped"], linewidth=1.5, linestyle="--")
    ax.annotate(f"drift at concurrency 1: {drift:.2f}x", (xs[0], drift), color=INK_MUTED,
                fontsize=8, xytext=(2, 6), textcoords="offset points")
    _style(ax, title="Upstream p50 ratio  (above the dashed line = beyond drift)",
           ylabel=f"{b_label} / {a_label}", xlabel="configured concurrency")

    ax = axes[1][1]
    _levels_axis(ax, a_levels)
    ax.plot(xs, [l["loop_lag_max_ms"] for l in a_levels], color=SERIES[0],
            linewidth=2, marker="o", markersize=5, label=a_label)
    ax.plot(xs, [l["loop_lag_max_ms"] for l in b_levels], color=SERIES[1],
            linewidth=2, marker="o", markersize=5, label=b_label)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    _style(ax, title="Peak event loop lag", ylabel="ms (symlog)",
           xlabel="configured concurrency")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="upper left")

    return _save(fig, out)


__all__ = __all__ + ["sweep_ab"]
