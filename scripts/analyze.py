"""Read a run's results and report what happened.

Every number in a write-up should be regenerable from committed raw data by a
single command, so this is that command. It reads the observations, the
telemetry series and the run descriptor, and emits the same figures whether it
is run today or in six weeks.

    python scripts/analyze.py results/geo_sample
    python scripts/analyze.py results/geo_sample --by template_id
    python scripts/analyze.py results/geo_sample --charts
    python scripts/analyze.py results/geo_sample --json > report.json

The printed table is not decoration: several palette slots sit below 3:1
contrast on a light surface, and a table view is what makes the figures
readable for someone who cannot separate them.
"""

from __future__ import annotations

import argparse
import json
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.ledger import read_run  # noqa: E402
from engine.telemetry import TELEMETRY_FILENAME, percentile, read_telemetry  # noqa: E402

USABLE = "complete"


def summarise(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts, rates, latency percentiles and cost for a set of observations."""
    if not observations:
        return {"requests": 0}

    dispositions = Counter(o.get("disposition", "unknown") for o in observations)
    total = len(observations)

    def column(name: str) -> list[float]:
        return [
            float(o[name]) for o in observations
            if o.get(name) is not None
        ]

    elapsed = column("elapsed_ms")
    upstream = column("upstream_ms")
    billed = column("billed_output_tokens")

    summary: dict[str, Any] = {
        "requests": total,
        "dispositions": dict(dispositions),
        "completion_rate": round(dispositions.get(USABLE, 0) / total, 4),
        "clipped_rate": round(dispositions.get("clipped", 0) / total, 4),
        "throttled_rate": round(dispositions.get("throttled", 0) / total, 4),
        "retried": sum(1 for o in observations if (o.get("attempts") or 1) > 1),
    }
    if elapsed:
        summary["latency_ms"] = {
            "p50": round(percentile(elapsed, 0.50), 1),
            "p95": round(percentile(elapsed, 0.95), 1),
            "p99": round(percentile(elapsed, 0.99), 1),
            "max": round(max(elapsed), 1),
        }
    if upstream:
        summary["upstream_ms"] = {
            "p50": round(percentile(upstream, 0.50), 1),
            "p95": round(percentile(upstream, 0.95), 1),
        }
    for name in ("dispatch_delay_ms", "gate_delay_ms"):
        values = column(name)
        if values:
            summary[name] = {"p95": round(percentile(values, 0.95), 1)}
    if billed:
        visible = sum(column("visible_output_tokens"))
        hidden = sum(column("hidden_output_tokens"))
        summary["tokens"] = {
            "input_total": int(sum(column("input_tokens"))),
            "cached_input_total": int(sum(column("cached_input_tokens"))),
            "billed_output_total": int(sum(billed)),
            "billed_output_mean": round(stats.mean(billed), 1),
            "billed_output_p95": round(percentile(billed, 0.95), 1),
            "billed_output_min": int(min(billed)),
            "billed_output_max": int(max(billed)),
            # The share that is reasoning rather than answer -- the figure that
            # makes naive "output tokens" accounting wrong.
            "reasoning_share": round(hidden / (visible + hidden), 4)
            if (visible + hidden)
            else 0.0,
        }
    return summary


def group_by(
    observations: Sequence[Mapping[str, Any]], dimension: str
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for observation in observations:
        buckets[str(observation.get(dimension))].append(observation)

    grouped: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(buckets.items()):
        elapsed = [float(r["elapsed_ms"]) for r in rows if r.get("elapsed_ms") is not None]
        billed = [
            float(r["billed_output_tokens"]) for r in rows
            if r.get("billed_output_tokens") is not None
        ]
        grouped[name] = {
            "requests": len(rows),
            "completion_rate": round(
                sum(1 for r in rows if r.get("disposition") == USABLE) / len(rows), 4
            ),
            "p50_ms": round(percentile(elapsed, 0.50), 1) if elapsed else 0.0,
            "p95_ms": round(percentile(elapsed, 0.95), 1) if elapsed else 0.0,
            "mean_billed_tokens": round(stats.mean(billed), 1) if billed else 0.0,
        }
    return grouped


def load_run(run_dir: Path) -> dict[str, Any]:
    observations = list(read_run(run_dir))
    telemetry = read_telemetry(run_dir / TELEMETRY_FILENAME)
    descriptor: dict[str, Any] = {}
    descriptor_path = run_dir / "run.json"
    if descriptor_path.exists():
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    return {
        "run_dir": str(run_dir),
        "observations": observations,
        "telemetry": telemetry,
        "descriptor": descriptor,
    }


def telemetry_summary(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}

    def column(name: str) -> list[float]:
        return [s[name] for s in samples if s.get(name) is not None]

    def peak(name: str) -> float | None:
        values = column(name)
        return max(values) if values else None

    lags = column("loop_lag_ms")
    return {
        "samples": len(samples),
        "span_s": max(column("t_s") or [0.0]),
        "loop_lag_ms_max": max(lags) if lags else None,
        "loop_lag_ms_p95": round(percentile(lags, 0.95), 3) if lags else None,
        "cpu_percent_max": peak("cpu_percent"),
        "rss_mb_max": peak("rss_mb"),
        "open_descriptors_max": peak("open_descriptors"),
        "disk_write_kb_s_max": peak("disk_write_kb_s"),
        "requests_per_s_max": peak("requests_per_s"),
        "output_tokens_per_s_max": peak("output_tokens_per_s"),
        "in_flight_max": peak("in_flight"),
    }


def _print_table(title: str, rows: Iterable[tuple[str, Any]]) -> None:
    print(f"\n{title}")
    for label, value in rows:
        print(f"  {label:<26} {value}")


def report(data: Mapping[str, Any], *, dimension: str | None) -> dict[str, Any]:
    observations = data["observations"]
    summary = summarise(observations)
    host = telemetry_summary(data["telemetry"])
    execution = (data["descriptor"].get("notes") or {}).get("execution") or {}

    print(f"run     {data['run_dir']}")
    if not observations:
        print("  no observations found "
              "(was the run issued with --persist none?)")
        return {"summary": summary, "telemetry": host}

    _print_table("outcomes", [
        ("requests", summary["requests"]),
        ("dispositions", summary["dispositions"]),
        ("completion rate", f"{summary['completion_rate']:.1%}"),
        ("clipped rate", f"{summary['clipped_rate']:.1%}"),
        ("throttled rate", f"{summary['throttled_rate']:.1%}"),
        ("retried", summary["retried"]),
    ])

    if "latency_ms" in summary:
        latency = summary["latency_ms"]
        _print_table("latency (ms)", [
            ("p50 / p95 / p99 / max",
             f"{latency['p50']:.0f} / {latency['p95']:.0f} / "
             f"{latency['p99']:.0f} / {latency['max']:.0f}"),
            ("upstream p50 / p95",
             f"{summary['upstream_ms']['p50']:.0f} / "
             f"{summary['upstream_ms']['p95']:.0f}"),
            ("queued for a worker p95", f"{summary.get('dispatch_delay_ms', {}).get('p95', 0):.0f}"),
            ("held by our budget p95", f"{summary.get('gate_delay_ms', {}).get('p95', 0):.0f}"),
        ])

    if "tokens" in summary:
        tokens = summary["tokens"]
        _print_table("tokens", [
            ("input total", f"{tokens['input_total']:,}"),
            ("cached input total", f"{tokens['cached_input_total']:,}"),
            ("billed output total", f"{tokens['billed_output_total']:,}"),
            ("billed per request", f"mean {tokens['billed_output_mean']:.0f}  "
                                   f"p95 {tokens['billed_output_p95']:.0f}  "
                                   f"range {tokens['billed_output_min']}-"
                                   f"{tokens['billed_output_max']}"),
            ("reasoning share of output", f"{tokens['reasoning_share']:.1%}"),
        ])

    shares = (execution.get("time_breakdown") or {}).get("shares") or {}
    if shares:
        _print_table("where request-seconds went", [
            (name.replace("_ms", "").replace("_", " "), f"{value:.1%}")
            for name, value in sorted(shares.items(), key=lambda kv: -kv[1])
        ])

    if host:
        _print_table("host", [
            ("samples / span", f"{host['samples']} over {host['span_s']:.0f}s"),
            ("loop lag p95 / max ms", f"{host['loop_lag_ms_p95']} / {host['loop_lag_ms_max']}"),
            ("cpu max %", host["cpu_percent_max"]),
            ("rss max MB", host["rss_mb_max"]),
            ("open descriptors max", host["open_descriptors_max"]),
            ("disk write max KB/s", host["disk_write_kb_s_max"]),
            ("peak req/s", host["requests_per_s_max"]),
            ("peak output tokens/s", host["output_tokens_per_s_max"]),
            ("in flight max", host["in_flight_max"]),
        ])

    grouped: dict[str, Any] = {}
    if dimension:
        grouped = group_by(observations, dimension)
        print(f"\nby {dimension}")
        print(f"  {'group':<26}{'n':>5}{'ok':>7}{'p50 ms':>9}{'p95 ms':>9}{'tokens':>9}")
        for name, row in grouped.items():
            print(f"  {name[:26]:<26}{row['requests']:>5}"
                  f"{row['completion_rate']:>7.0%}{row['p50_ms']:>9.0f}"
                  f"{row['p95_ms']:>9.0f}{row['mean_billed_tokens']:>9.0f}")

    return {
        "run_dir": data["run_dir"],
        "summary": summary,
        "telemetry": host,
        "time_breakdown": execution.get("time_breakdown"),
        "grouped": grouped,
        "grouped_by": dimension,
    }


def draw(data: Mapping[str, Any], out_dir: Path, *, dimension: str | None) -> list[Path]:
    from charts import breakdown, grouped_latency, latency, timeseries

    name = Path(data["run_dir"]).name
    written: list[Path] = []

    if data["telemetry"]:
        written.append(timeseries(
            data["telemetry"], out_dir / "timeseries.png",
            title=f"{name} — over time",
        ))
    if data["observations"]:
        written.append(latency(
            data["observations"], out_dir / "distribution.png",
            title=f"{name} — distributions",
        ))
        execution = (data["descriptor"].get("notes") or {}).get("execution") or {}
        shares = (execution.get("time_breakdown") or {}).get("shares") or {}
        dispositions = Counter(
            o.get("disposition", "unknown") for o in data["observations"]
        )
        if shares:
            written.append(breakdown(
                shares, dispositions, out_dir / "breakdown.png",
                title=f"{name} — composition",
            ))
        if dimension:
            written.append(grouped_latency(
                group_by(data["observations"], dimension),
                out_dir / f"by_{dimension}.png",
                title=f"{name} — by {dimension}", dimension=dimension,
            ))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", help="a results/<workload> directory")
    parser.add_argument("--by", default=None,
                        help="group by an observation field, e.g. template_id, category")
    parser.add_argument("--charts", action="store_true", help="also write PNG figures")
    parser.add_argument("--json", action="store_true",
                        help="emit the report as JSON instead of a table")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        parser.error(f"no such run directory: {run_dir}")

    data = load_run(run_dir)

    if args.json:
        payload = report_quiet(data, dimension=args.by)
        print(json.dumps(payload, indent=2))
    else:
        report(data, dimension=args.by)

    if args.charts:
        written = draw(data, run_dir / "charts", dimension=args.by)
        if not args.json:
            print("\ncharts")
            for path in written:
                print(f"  {path}")
    return 0


def report_quiet(data: Mapping[str, Any], *, dimension: str | None) -> dict[str, Any]:
    """The report payload without printing, for ``--json``."""
    observations = data["observations"]
    execution = (data["descriptor"].get("notes") or {}).get("execution") or {}
    return {
        "run_dir": data["run_dir"],
        "summary": summarise(observations),
        "telemetry": telemetry_summary(data["telemetry"]),
        "time_breakdown": execution.get("time_breakdown"),
        "grouped": group_by(observations, dimension) if dimension else {},
        "grouped_by": dimension,
    }


if __name__ == "__main__":
    raise SystemExit(main())
