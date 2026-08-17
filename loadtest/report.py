import statistics
from loadtest.runner import LoadTestResult, _SLOW_SINGLE_ATTEMPT_THRESHOLD_S


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def summarize(result: LoadTestResult, label: str = "") -> dict:
    successes = [r for r in result.results if r.success]
    failures = [r for r in result.results if not r.success]
    latencies = [r.latency_s for r in successes]

    total_output_tokens = sum(r.output_tokens for r in successes)
    total_input_tokens = sum(r.input_tokens for r in successes)

    retried_successes = [r for r in successes if r.attempt_count > 1]

    slow_single_attempt = [
        r for r in successes
        if r.attempt_count == 1 and r.latency_s > _SLOW_SINGLE_ATTEMPT_THRESHOLD_S
    ]

    latency_by_kind: dict = {}
    for kind in sorted(set(r.prompt_kind for r in successes)):
        kind_latencies = [r.latency_s for r in successes if r.prompt_kind == kind]
        latency_by_kind[kind] = {
            "count": len(kind_latencies),
            "p50_latency_s": round(percentile(kind_latencies, 50), 3),
            "p95_latency_s": round(percentile(kind_latencies, 95), 3),
            "mean_latency_s": round(statistics.mean(kind_latencies), 3) if kind_latencies else 0.0,
            "max_latency_s": round(max(kind_latencies), 3) if kind_latencies else 0.0
        }

    error_breakdown: dict = {}
    for r in failures:
        error_breakdown[r.error_type] = error_breakdown.get(r.error_type, 0) + 1

    summary = {
        "label": label,
        "total_requests": len(result.results),
        "successes": len(successes),
        "failures": len(failures),
        "error_rate_pct": round(100 * len(failures) / len(result.results), 2) if result.results else 0.0,
        "error_breakdown": error_breakdown,
        "retried_success_count": len(retried_successes),
        "max_attempt_count": max((r.attempt_count for r in successes), default=1),
        "slow_single_attempt_count": len(slow_single_attempt),
        "latency_by_kind": latency_by_kind,
        "wall_clock_s": round(result.wall_clock_s, 2),
        "p50_latency_s": round(percentile(latencies, 50), 3),
        "p95_latency_s": round(percentile(latencies, 95), 3),
        "p99_latency_s": round(percentile(latencies, 99), 3),
        "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "max_latency_s": round(max(latencies), 3) if latencies else 0.0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_sec": round(total_output_tokens / result.wall_clock_s, 1) if result.wall_clock_s else 0.0,
        "requests_per_sec": round(len(successes) / result.wall_clock_s, 2) if result.wall_clock_s else 0.0,
    }
    return summary


def print_summary(summary: dict):
    label = summary["label"] or "run"
    print(f"\n=== {label} ===")
    print(f"  requests:        {summary['total_requests']}  "
          f"(success={summary['successes']}, failed={summary['failures']}, "
          f"error_rate={summary['error_rate_pct']}%)")
    print(f"  wall clock:      {summary['wall_clock_s']}s")
    print(f"  latency (s):     p50={summary['p50_latency_s']}  "
          f"p95={summary['p95_latency_s']}  p99={summary['p99_latency_s']}  "
          f"mean={summary['mean_latency_s']}  max={summary['max_latency_s']}")
    print(f"  throughput:      {summary['requests_per_sec']} req/s, "
          f"{summary['output_tokens_per_sec']} output tokens/s")
    print(f"  tokens:          in={summary['total_input_tokens']}  out={summary['total_output_tokens']}")
    if summary["latency_by_kind"]:
        parts = []
        for kind, stats in summary["latency_by_kind"].items():
            parts.append(f"{kind} (n={stats['count']}): p50={stats['p50_latency_s']} "
                         f"p95={stats['p95_latency_s']} max={stats['max_latency_s']}")
        print(f"  by prompt kind:  " + "  |  ".join(parts))
    if summary["retried_success_count"]:
        print(f"  retries:         {summary['retried_success_count']} successful requests needed a retry "
              f"(max attempts for one request: {summary['max_attempt_count']})")
    if summary["slow_single_attempt_count"]:
        print(f"  slow (1 try):    {summary['slow_single_attempt_count']} requests succeeded on a single "
              f"attempt but took >{_SLOW_SINGLE_ATTEMPT_THRESHOLD_S:.0f}s — silent slow-path, no error raised")
    if summary["error_breakdown"]:
        print(f"  error breakdown: {summary['error_breakdown']}")


def print_ramp_table(by_step: dict, summaries_by_step: dict):
    print("\n=== Ramp summary ===")
    header = f"{'concurrency':>11} | {'p50':>7} | {'p95':>7} | {'p99':>7} | {'err%':>6} | {'req/s':>7} | {'tok/s':>7}"
    print(header)
    print("-" * len(header))
    for concurrency, summary in summaries_by_step.items():
        print(f"{concurrency:>11} | {summary['p50_latency_s']:>7} | {summary['p95_latency_s']:>7} | "
              f"{summary['p99_latency_s']:>7} | {summary['error_rate_pct']:>6} | "
              f"{summary['requests_per_sec']:>7} | {summary['output_tokens_per_sec']:>7}")
