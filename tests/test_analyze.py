"""Analysis math.

These pin the numbers that end up in the write-up, so a regression here is a
regression in the claims, not just in the code.
"""

from __future__ import annotations

import pytest

from bench.analyze import percentile, summarize
from bench.pricing import cost_of, estimate_cost
from bench.record import RequestRecord, RunWriter, read_run
from llm.types import Usage


def record(**kwargs) -> RequestRecord:
    base = dict(
        run_id="r",
        seq=0,
        workload="short",
        started_at=1000.0,
        latency_s=1.0,
        input_tokens=100,
        output_tokens=200,
        cost_usd=0.001,
    )
    base.update(kwargs)
    return RequestRecord(**base)


def test_percentile_uses_nearest_rank():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == 5
    assert percentile(values, 90) == 9
    assert percentile(values, 100) == 10
    assert percentile([], 50) != percentile([], 50)  # nan


def test_the_two_error_rates_diverge_as_designed():
    """The headline claim of the whole analysis module.

    Ten requests, all eventually successful, each after two retries. A report
    that only counts delivered outcomes says the service is perfectly healthy;
    a report that counts attempts says two thirds of them failed. Both are true
    and they mean completely different things.
    """
    records = [
        record(seq=i, outcome="ok", attempts=3, retry_count=2, retry_status_codes=[429, 429])
        for i in range(10)
    ]
    summary = summarize(records)

    assert summary.delivered_failure_rate == 0.0
    assert summary.total_attempts == 30
    assert summary.failed_attempts == 20
    assert abs(summary.offered_attempt_error_rate - 2 / 3) < 1e-9
    assert summary.throttled_attempts == 20


def test_429_and_5xx_are_counted_separately():
    records = [
        record(seq=0, retry_count=2, retry_status_codes=[429, 503]),
        record(seq=1, retry_count=1, retry_status_codes=[500]),
    ]
    summary = summarize(records)
    assert summary.throttled_attempts == 1
    assert summary.server_error_attempts == 2


def test_wasted_spend_counts_money_that_bought_nothing():
    # Costs are derived from tokens now, not read from the record, so a rate
    # correction retroactively fixes the archive. One million output tokens at
    # the on-demand Flash rate is $2.50.
    records = [
        record(seq=0, outcome="ok", input_tokens=0, output_tokens=1_000_000),
        record(seq=1, outcome="blocked", input_tokens=0, output_tokens=1_000_000),
        record(seq=2, outcome="empty", input_tokens=0, output_tokens=1_000_000),
    ]
    summary = summarize(records)

    assert summary.cost_usd == pytest.approx(7.50)
    assert summary.wasted_cost_usd == pytest.approx(5.00)
    # Cost per success divides *total* spend by successes: the money burned on
    # blocked and truncated answers is part of what a working answer cost.
    assert summary.cost_per_success_usd == pytest.approx(7.50)


def test_clean_and_retried_latencies_are_reported_separately():
    """Retried requests carry backoff sleep in their latency. Mixing them into
    one histogram makes the client's own waiting look like server slowness."""
    records = [record(seq=i, latency_s=1.0) for i in range(5)]
    records += [record(seq=5 + i, latency_s=9.0, retry_count=1, attempts=2) for i in range(5)]
    summary = summarize(records)

    assert summary.latency_clean["p50"] == 1.0
    assert summary.latency_retried["p50"] == 9.0
    assert summary.latency["n"] == 10


def test_reasoning_latency_regression_recovers_a_known_slope():
    """1 second of latency per 1000 reasoning tokens, planted exactly."""
    records = [record(seq=i, reasoning_tokens=i * 100, latency_s=0.5 + i * 0.1) for i in range(20)]
    summary = summarize(records)

    assert summary.reasoning_latency_corr is not None
    assert summary.reasoning_latency_corr > 0.99
    assert abs(summary.reasoning_latency_slope_s_per_ktok - 1.0) < 1e-6


def test_reasoning_share_of_billable_output():
    records = [record(seq=0, output_tokens=1000, reasoning_tokens=800)]
    summary = summarize(records)
    assert abs(summary.reasoning_share - 0.8) < 1e-9


def test_goodput_counts_only_successful_answers():
    records = [record(seq=i, started_at=1000.0, latency_s=1.0) for i in range(4)]
    records[0].outcome = "blocked"
    records[1].outcome = "error"
    summary = summarize(records)

    assert summary.requests == 4
    assert summary.goodput_rps < summary.attempted_rps


def test_thinking_tokens_dominate_the_cost_estimate():
    """The pre-flight estimator must price thinking, or a 'cheap' ablation
    quietly costs several times its estimate."""
    without = estimate_cost("gemini-2.5-flash", 100, 60, 200)
    with_thinking = estimate_cost("gemini-2.5-flash", 100, 60, 200 + 2048)
    assert with_thinking > without * 5


def test_pricing_matches_versioned_model_names():
    """Vertex serves `gemini-2.5-flash-002` when you ask for the alias."""
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_of("gemini-2.5-flash-002", usage) == cost_of("gemini-2.5-flash", usage)


def test_run_file_round_trips(tmp_path):
    path = tmp_path / "run.jsonl"
    with RunWriter(path, {"label": "unit", "mode": "closed_loop"}) as writer:
        writer.record(record(seq=0, retry_status_codes=[429]))
        writer.sample({"at": 1.0, "event_loop_lag_s": 0.001, "open_fds": 40})

    meta, records, samples = read_run(path)
    assert meta["label"] == "unit"
    assert len(records) == 1
    assert records[0].retry_status_codes == [429]
    assert samples[0]["open_fds"] == 40


def test_empty_run_summarizes_without_crashing():
    summary = summarize([])
    assert summary.requests == 0
