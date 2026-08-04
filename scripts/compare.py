"""Compare runs across a sweep.

Reads several `results/<name>/` directories and puts them side by side, which
is the only way a ceiling is visible: one run tells you a rate, a series tells
you where the rate stops rising and what started costing instead.

    python scripts/compare.py results/sweep_c*
    python scripts/compare.py results/sweep_c* --charts
    python scripts/compare.py results/sweep_c* --json > sweep.json

Levels are read from each run's own descriptor rather than from its directory
name, so the x axis is what the run actually used rather than what it was
called.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.ledger import read_run  # noqa: E402
from engine.telemetry import TELEMETRY_FILENAME, read_telemetry  # noqa: E402


def load_level(run_dir: Path) -> dict[str, Any] | None:
    """Everything one level contributes to the comparison."""
    descriptor_path = run_dir / "run.json"
    if not descriptor_path.exists():
        return None
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    execution = (descriptor.get("notes") or {}).get("execution") or {}
    config = descriptor.get("config") or {}

    observations = list(read_run(run_dir))
    telemetry = read_telemetry(run_dir / TELEMETRY_FILENAME)

    def peak(name: str) -> float:
        values = [s[name] for s in telemetry if s.get(name) is not None]
        return max(values) if values else 0.0

    latency = execution.get("latency_ms") or {}
    shares = (execution.get("time_breakdown") or {}).get("shares") or {}

    return {
        "name": run_dir.name,
        # The level the run actually used, not what the folder is called.
        "concurrency": (config.get("regulator") or {}).get("max_concurrent", 0),
        "requests": execution.get("items_attempted", len(observations)),
        "duration_s": execution.get("duration_s", 0.0),
        "throughput_rps": execution.get("throughput_rps", 0.0),
        "completion_rate": execution.get("completion_rate", 0.0),
        "dispositions": execution.get("dispositions") or dict(
            Counter(o.get("disposition") for o in observations)
        ),
        "p50_ms": latency.get("elapsed_p50", 0.0),
        "p95_ms": latency.get("elapsed_p95", 0.0),
        "p99_ms": latency.get("elapsed_p99", 0.0),
        "max_ms": latency.get("elapsed_max", 0.0),
        "upstream_p50_ms": latency.get("upstream_p50", 0.0),
        "upstream_p95_ms": latency.get("upstream_p95", 0.0),
        "queue_p95_ms": latency.get("dispatch_p95", 0.0),
        "gate_p95_ms": latency.get("gate_p95", 0.0),
        "share_upstream": shares.get("waiting_upstream_ms", 0.0),
        "share_queued": shares.get("queued_for_worker_ms", 0.0),
        "share_gated": shares.get("gated_by_budget_ms", 0.0),
        "cpu_max": peak("cpu_percent"),
        "loop_lag_max_ms": peak("loop_lag_ms"),
        "rss_max_mb": peak("rss_mb"),
        "disk_write_max_kb_s": peak("disk_write_kb_s"),
        "peak_rps": peak("requests_per_s"),
        "peak_out_tok_s": peak("output_tokens_per_s"),
        "billed_output": execution.get("billed_output_tokens", 0),
        "throttles": (execution.get("regulator") or {}).get("throttle_signals", 0),
    }


def load_all(paths: Sequence[str]) -> list[dict[str, Any]]:
    levels = [load_level(Path(p)) for p in paths]
    return sorted(
        (level for level in levels if level), key=lambda level: level["concurrency"]
    )


#: Degradation predicate. A level degrades when *any* of these trips.
FLOOR_COMPLETION_RATE = 0.99
CEILING_LATENCY_RATIO = 2.0     # p95 against the lowest level's p95
CEILING_THROTTLE_RATIO = 0.01


def classify_levels(levels: Sequence[Mapping[str, Any]]) -> None:
    """Mark each level healthy or degraded, in place.

    Highest-throughput is the wrong criterion and actively misleading here:
    two levels reached ~53 req/s, and the higher one paid seven times the
    latency for it. The predicate that matters counts a level as degraded when
    completion drops, throttling appears, or p95 exceeds twice the baseline --
    so the answer is the *last healthy* level, not the fastest one.
    """
    if not levels:
        return
    baseline_p95 = max(levels[0]["p95_ms"], 1.0)
    for level in levels:
        reasons = []
        if level["completion_rate"] < FLOOR_COMPLETION_RATE:
            reasons.append(f"completion {level['completion_rate']:.1%}")
        ratio = level["p95_ms"] / baseline_p95
        if ratio > CEILING_LATENCY_RATIO:
            reasons.append(f"p95 {ratio:.1f}x baseline")
        if level["requests"] and (
            level["throttles"] / level["requests"] > CEILING_THROTTLE_RATIO
        ):
            reasons.append("throttled")
        level["p95_ratio"] = round(ratio, 2)
        level["degraded"] = bool(reasons)
        level["degraded_because"] = reasons


def last_healthy(levels: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The highest level that had not degraded. The number worth quoting."""
    healthy = [level for level in levels if not level.get("degraded")]
    return max(healthy, key=lambda level: level["concurrency"]) if healthy else None


def print_table(levels: Sequence[Mapping[str, Any]]) -> None:
    print(
        f"{'level':>6}{'reqs':>6}{'dur_s':>7}{'req/s':>8}{'p50':>8}{'p95':>8}"
        f"{'p99':>8}{'p95/base':>9}{'cpu%':>6}{'lag_ms':>8}{'rss':>6}{'429s':>6}"
        f"  state"
    )
    for level in levels:
        others = {k: v for k, v in level["dispositions"].items() if k != "complete"}
        state = (
            "DEGRADED: " + ", ".join(level["degraded_because"])
            if level.get("degraded")
            else "ok"
        )
        if others:
            state += f"  {others}"
        print(
            f"{level['concurrency']:>6}{level['requests']:>6}"
            f"{level['duration_s']:>7.1f}{level['throughput_rps']:>8.2f}"
            f"{level['p50_ms']:>8.0f}{level['p95_ms']:>8.0f}{level['p99_ms']:>8.0f}"
            f"{level.get('p95_ratio', 0):>8.1f}x{level['cpu_max']:>6.0f}"
            f"{level['loop_lag_max_ms']:>8.0f}{level['rss_max_mb']:>6.0f}"
            f"{level['throttles']:>6}  {state}"
        )

    if not levels:
        return
    baseline = levels[0]
    healthy = last_healthy(levels)
    fastest = max(levels, key=lambda level: level["throughput_rps"])

    print(f"\nbaseline: concurrency {baseline['concurrency']}, "
          f"p50 {baseline['p50_ms']:.0f}ms, p95 {baseline['p95_ms']:.0f}ms")
    if healthy:
        print(f"last healthy level: concurrency {healthy['concurrency']} at "
              f"{healthy['throughput_rps']:.1f} req/s, p50 {healthy['p50_ms']:.0f}ms")
    if fastest["concurrency"] != (healthy or {}).get("concurrency"):
        # Worth saying explicitly: the fastest level is not the one to run.
        print(f"fastest level was {fastest['concurrency']} at "
              f"{fastest['throughput_rps']:.1f} req/s -- but p50 "
              f"{fastest['p50_ms']:.0f}ms, "
              f"{fastest['p50_ms'] / max(baseline['p50_ms'], 1):.0f}x the baseline "
              f"for no more work")

    total_throttles = sum(level["throttles"] for level in levels)
    print(
        f"vendor throttles across the whole sweep: {total_throttles}"
        + ("" if total_throttles else "  <- the vendor never pushed back")
    )
    saturated = [l for l in levels if l["cpu_max"] >= 100]
    if saturated:
        print(f"CPU saturated (>=100%, one core) from concurrency "
              f"{min(l['concurrency'] for l in saturated)} upward")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="results/<name> directories")
    parser.add_argument("--charts", action="store_true")
    parser.add_argument("--out", default="results/sweep", help="where charts go")
    parser.add_argument("--against", nargs="*", default=None,
                        help="a second set of runs to compare against")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    levels = load_all(args.runs)
    if not levels:
        parser.error("no runs with a run.json found")
    classify_levels(levels)

    if args.json:
        print(json.dumps({"levels": levels, "last_healthy": last_healthy(levels)}, indent=2))
    else:
        print_table(levels)

    if args.charts:
        from charts import sweep_outcomes, sweep_overview

        out = Path(args.out)
        written = [
            sweep_overview(levels, out / "sweep_overview.png"),
            sweep_outcomes(levels, out / "sweep_outcomes.png"),
        ]
        if args.against:
            from charts import sweep_ab

            other = load_all(args.against)
            classify_levels(other)
            written.append(
                sweep_ab(
                    levels,
                    other,
                    out / "sweep_ab.png",
                    a_label=Path(args.runs[0]).parent.name or "A",
                    b_label=Path(args.against[0]).parent.name or "B",
                )
            )
        if not args.json:
            print("\ncharts")
            for path in written:
                print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
