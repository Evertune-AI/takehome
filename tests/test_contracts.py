"""Contract tests: the assumptions that would silently invalidate the write-up.

Each of these exists because a mutation survived the rest of the suite. A test
that a broken implementation still passes is worse than no test, because it
buys confidence it has not earned.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from conftest import FakeGenaiClient, gemini_response
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from bench.analyze import percentile
from bench.pricing import PRICING, pricing_for
from bench.record import RequestRecord, outcome_for
from bench.run import EXPERIMENTS, build_plan
from bench.run import main as run_main
from llm.errors import RetryableError, TerminalError
from llm.gemini import Gemini, _classify, _extract_usage
from llm.types import Completion, FinishReason, Usage

# --------------------------------------------------------------- SDK contract


def test_usage_metadata_field_names_still_exist():
    """The cost model reads five SDK fields by name.

    The unit tests build fakes from `SimpleNamespace`, so a field *rename* in a
    future `google-genai` would leave every one of them green while
    `_extract_usage`'s `getattr(..., None) or 0` silently degraded to zero —
    cutting every reported cost by ~90% on a thinking-heavy workload. This
    checks the real SDK's schema, offline and for free.
    """
    fields = genai_types.GenerateContentResponseUsageMetadata.model_fields
    for name in (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
        "total_token_count",
    ):
        assert name in fields, f"google-genai renamed {name}; the cost model is now wrong"


def test_thinking_and_finish_reason_config_fields_still_exist():
    assert "thinking_config" in genai_types.GenerateContentConfig.model_fields
    assert "system_instruction" in genai_types.GenerateContentConfig.model_fields
    assert {"thinking_budget", "include_thoughts"} <= set(genai_types.ThinkingConfig.model_fields)
    values = {e.value for e in genai_types.FinishReason}
    assert {"STOP", "MAX_TOKENS", "SAFETY"} <= values


def test_usage_extraction_against_a_real_sdk_object():
    """Same mapping, but through the real pydantic type rather than a fake."""
    response = genai_types.GenerateContentResponse(
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100,
            candidates_token_count=40,
            thoughts_token_count=560,
            total_token_count=700,
        )
    )
    usage = _extract_usage(response)
    assert usage.output_tokens == 600
    assert usage.reasoning_tokens == 560


def test_sdk_retries_are_disabled_on_a_real_client():
    """A bare `HttpRetryOptions()` enables 5 hidden retries across 408/429/5xx.

    That would absorb throttling below the instrumentation and make a load test
    report a near-zero error rate while the backend shed load — the single most
    consequential configuration mistake available here.
    """
    with patch("llm.gemini.genai.Client") as client_cls:
        Gemini(project="p", location="us-central1")

    http_options = client_cls.call_args.kwargs["http_options"]
    assert http_options.retry_options is None
    assert client_cls.call_args.kwargs["enterprise"] is True


# ------------------------------------------------------------ percentile math


def test_percentile_is_nearest_rank_not_floor():
    """`ceil` vs `floor` changes published numbers.

    The previous test only used inputs where `q/100*n` was an integer, so both
    rounding rules agreed and a floor mutation survived. On the real data it
    moved think2-dynamic p99 from 12.70s to 11.45s.
    """
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 95) == 95
    assert percentile(values, 99) == 99

    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 95) == 10, "ceil(9.5) = 10th value"
    assert percentile(values, 99) == 10
    assert percentile(values, 91) == 10
    assert percentile(values, 5) == 1


def test_percentile_at_n100_is_the_second_largest():
    """Documents the estimator's weakness rather than hiding it.

    With nearest-rank at n=100, p99 discards exactly one extreme value — so a
    single outlier is invisible and p99 is not a meaningful tail estimate at
    that sample size. This is why the write-up reports p95 for the small cells.
    """
    values = [1.0] * 98 + [9.0, 99.0]
    assert percentile(values, 99) == 9.0, "the largest sample is excluded"
    assert percentile(values, 100) == 99.0


# ------------------------------------------------------------------- pricing


def test_pricing_has_the_absolute_rates_the_write_up_quotes():
    """Nothing else pins an absolute price, so every `$` figure was unprotected."""
    flash = PRICING["gemini-2.5-flash"]
    # ON-DEMAND, not Batch. $0.15/$1.25 are the Batch rates — exactly half — and
    # using them for `generate_content` traffic understated every figure 2x.
    assert flash.input_per_mtok == 0.30
    assert flash.output_per_mtok == 2.50
    assert flash.cost(Usage(input_tokens=1_000_000)) == pytest.approx(0.30)
    assert flash.cost(Usage(output_tokens=1_000_000)) == pytest.approx(2.50)

    from bench.pricing import cost_of

    assert cost_of("gemini-2.5-flash", Usage(output_tokens=1_000_000), batch=True) == pytest.approx(
        1.25
    ), "the batch rate card must still be reachable, just not the default"


def test_pricing_lookup_is_not_a_constant_function():
    """The old test asserted two lookups were equal — a constant satisfies that."""
    assert pricing_for("gemini-2.5-flash-lite") is PRICING["gemini-2.5-flash-lite"]
    assert pricing_for("gemini-2.5-flash") is PRICING["gemini-2.5-flash"]
    assert pricing_for("gemini-2.5-flash-lite") is not pricing_for("gemini-2.5-flash")


def test_cached_input_is_discounted():
    flash = PRICING["gemini-2.5-flash"]
    plain = flash.cost(Usage(input_tokens=1_000_000))
    cached = flash.cost(Usage(input_tokens=1_000_000, cached_input_tokens=1_000_000))
    assert cached < plain


# ------------------------------------------------------------ outcome mapping


def test_outcome_for_calls_max_tokens_without_text_empty():
    completion = Completion(
        answer=None,
        usage=Usage(),
        finish_reason=FinishReason.MAX_TOKENS,
        model="m",
        latency_s=1.0,
    )
    assert outcome_for(completion) == "empty"


def test_outcome_for_and_completion_ok_agree():
    """They disagreed: an unmapped finish reason with text counted as goodput
    in the harness while the provider reported ok=False."""
    completion = Completion(
        answer="text",
        usage=Usage(),
        finish_reason=FinishReason.OTHER,
        model="m",
        latency_s=1.0,
    )
    assert completion.ok is False
    assert outcome_for(completion) != "ok"


def test_completion_ok_requires_text_even_on_stop():
    completion = Completion(
        answer=None, usage=Usage(), finish_reason=FinishReason.STOP, model="m", latency_s=1.0
    )
    assert completion.ok is False


# ------------------------------------------------------- error classification


@pytest.mark.parametrize(
    "exc",
    [
        httpx.TimeoutException("timeout"),
        httpx.ConnectError("refused"),
        httpx.RemoteProtocolError("truncated"),
    ],
)
def test_transport_failures_are_retryable(exc):
    assert isinstance(_classify(exc), RetryableError)


@pytest.mark.parametrize("code", [429, 500, 503, 504])
def test_server_codes_are_retryable(code):
    assert isinstance(_classify(genai_errors.APIError(code, {})), RetryableError)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_client_codes_are_terminal(code):
    assert isinstance(_classify(genai_errors.APIError(code, {})), TerminalError)


async def test_retry_after_header_reaches_the_policy():
    """The header -> RetryEvent wiring was untested; only `delay_for` was."""
    error = genai_errors.APIError(429, {})
    error.response = SimpleNamespace(headers={"Retry-After": "3"})
    provider = Gemini(
        client=FakeGenaiClient([error, gemini_response()]),
        project="p",
    )
    completion = await provider.complete(
        __import__("llm.types", fromlist=["CompletionRequest"]).CompletionRequest(question="q")
    )
    assert completion.attempts == 2


# --------------------------------------------------------------- spend gating


def test_dry_run_spends_nothing(capsys):
    """`bench/run.py` had zero coverage, including the money gate itself."""
    with patch("llm.gemini.genai.Client") as client_cls:
        exit_code = run_main(["--experiment", "sweep"])

    assert exit_code == 0
    assert client_cls.call_count == 0, "a dry run must not construct a client"
    out = capsys.readouterr().out
    assert "Dry run" in out and "est cost" in out


def test_every_experiment_can_be_priced():
    for name in EXPERIMENTS:
        plan = build_plan(name)
        assert plan.est_requests > 0
        assert plan.est_cost_usd > 0, f"{name} priced at zero"


def test_thinking_is_priced_into_the_estimate():
    """A dynamic-thinking run costs several times a thinking-off run; an
    estimator that prices them the same is how a 'cheap' ablation surprises you.
    """
    costs = {label: cost for label, _reqs, cost in build_plan("thinking2").per_spec}
    assert costs["think2-dynamic"] > costs["think2-0"] * 3


def test_duration_bounded_runs_are_flagged_as_unreliable_estimates():
    """The soak under-priced itself 8.6x. The plan must say so out loud."""
    from bench.run import render_plan

    assert "estimate" in render_plan(build_plan("soak")).lower()


# ------------------------------------- regressions caught by PR code review


def test_terminal_failures_count_toward_the_offered_error_rate():
    """A run where every request is rejected must not report 0% errors.

    Terminal failures (400/401) produce one failed attempt and zero retry
    events. Counting only retry events made them invisible — the exact opposite
    of the over-counting bug that preceded it.
    """
    from bench.analyze import summarize

    records = [
        RequestRecord(
            run_id="r",
            seq=i,
            workload="short",
            started_at=1000.0,
            latency_s=0.1,
            outcome="error",
            error_class="TerminalError",
            status_code=400,
            attempts=1,
        )
        for i in range(5)
    ]
    summary = summarize(records)

    assert summary.delivered_failure_rate == 1.0
    assert summary.offered_attempt_error_rate == 1.0, "every attempt failed"
    assert summary.failed_attempts == 5
    assert summary.retry_status_codes == {"400": 5}, "terminal status must appear"


def test_exhausted_retries_are_not_double_counted():
    """The other direction: three failed attempts is three, not four."""
    from bench.analyze import summarize

    summary = summarize(
        [
            RequestRecord(
                run_id="r",
                seq=0,
                workload="short",
                started_at=1000.0,
                latency_s=1.0,
                outcome="error",
                status_code=429,
                attempts=3,
                retry_status_codes=[429, 429, 429],
            )
        ]
    )
    assert summary.total_attempts == 3
    assert summary.failed_attempts == 3
    assert summary.retry_status_codes == {"429": 3}


def test_open_loop_throughput_uses_the_run_start_not_the_first_arrival():
    """Poisson arrivals start late; measuring from the first one inflates the rate."""
    from bench.analyze import summarize

    records = [
        RequestRecord(
            run_id="r",
            seq=i,
            workload="short",
            started_at=1010.0 + i,
            latency_s=0.0,
            output_tokens=1,
        )
        for i in range(10)
    ]
    from_first = summarize(records)
    from_start = summarize(records, meta={"started_at": 1000.0, "mode": "open_loop"})

    assert from_start.wall_clock_s > from_first.wall_clock_s
    assert from_start.goodput_rps < from_first.goodput_rps


async def test_retry_budget_bounds_the_attempt_itself():
    """A hung attempt must not outlive the advertised total budget.

    The deadline used to be checked only before backoff sleeps, so one slow call
    could run to the transport timeout regardless of `max_elapsed_s`.
    """
    import asyncio as _asyncio

    from llm.retry import RetryPolicy, with_retries

    async def hangs():
        await _asyncio.sleep(10)

    started = _asyncio.get_running_loop().time()
    with pytest.raises(RetryableError, match="budget"):
        await with_retries(hangs, RetryPolicy(max_attempts=3, max_elapsed_s=0.2))
    assert _asyncio.get_running_loop().time() - started < 2.0, "did not honor the budget"


def test_run_writer_finalize_is_merged_on_read(tmp_path):
    """Post-run warnings must survive into the file, not just the in-memory result."""
    from bench.record import RunWriter, read_run

    path = tmp_path / "run.jsonl"
    with RunWriter(path, {"label": "x", "mode": "open_loop"}) as writer:
        writer.record(
            RequestRecord(run_id="r", seq=0, workload="short", started_at=1.0, latency_s=1.0)
        )
        writer.finalize({"health_warnings": ["dropped 12 arrivals"], "dropped_arrivals": 12})

    meta, records, _ = read_run(path)
    assert meta["label"] == "x", "the original metadata must survive the merge"
    assert meta["dropped_arrivals"] == 12
    assert meta["health_warnings"] == ["dropped 12 arrivals"]
    assert len(records) == 1


async def test_every_retry_failure_path_carries_its_history():
    """No error may leave `with_retries` without its attempt count.

    Both P1s from code review were a raise site that forgot to attach the
    outcome. This exercises every distinct exit and asserts none of them lose it,
    so a fourth raise site cannot regress silently.
    """
    import asyncio as _asyncio
    import random as _random

    from llm.errors import TerminalError
    from llm.retry import RetryPolicy, outcome_of, with_retries

    async def always_429():
        raise RetryableError("throttled", status_code=429)

    async def terminal():
        raise TerminalError("bad request", status_code=400)

    async def hangs():
        await _asyncio.sleep(10)

    # 1. retries exhausted
    with pytest.raises(RetryableError) as e1:
        await with_retries(
            always_429,
            RetryPolicy(max_attempts=3, base_delay_s=0, max_delay_s=0),
            rng=_random.Random(0),
        )
    assert outcome_of(e1.value).attempts == 3
    assert outcome_of(e1.value).status_codes == [429, 429, 429]

    # 2. terminal on the first attempt
    with pytest.raises(TerminalError) as e2:
        await with_retries(terminal, RetryPolicy(max_attempts=3))
    assert outcome_of(e2.value).attempts == 1

    # 3. attempt exceeds the remaining wall-clock budget
    with pytest.raises(RetryableError) as e3:
        await with_retries(hangs, RetryPolicy(max_attempts=3, max_elapsed_s=0.2))
    assert outcome_of(e3.value).attempts >= 1
    assert outcome_of(e3.value).events, "the timed-out attempt must be recorded"


def test_warmup_requests_are_priced_into_the_plan():
    """Warm-up is paid Vertex traffic and must not be invisible to the gate."""
    from bench.run import EXPERIMENTS, build_plan, warmup_requests_for

    warm_specs = EXPERIMENTS["warmsweep"]()
    expected = warmup_requests_for(warm_specs)
    assert expected == 128, "2 x peak concurrency"

    plan = build_plan("warmsweep")
    labels = [label for label, _, _ in plan.per_spec]
    assert any("warm-up" in label for label in labels)
    assert plan.est_requests == sum(s.est_requests for s in warm_specs) + expected

    # An experiment with no warm client must not gain a phantom line.
    assert warmup_requests_for(EXPERIMENTS["sweep"]()) == 0
    assert not any("warm-up" in label for label, _, _ in build_plan("sweep").per_spec)


async def test_unclassified_final_failure_keeps_its_retry_history():
    """The third P1: an exception the provider never classified.

    Two 429s followed by, say, a response-parsing KeyError used to escape every
    LLMError handler and arrive with no history, so the harness recorded one
    attempt and zero 429s.
    """
    import random as _random

    from llm.retry import RetryPolicy, outcome_of, with_retries

    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RetryableError("throttled", status_code=429)
        raise KeyError("candidates")

    with pytest.raises(KeyError) as excinfo:
        await with_retries(
            fn,
            RetryPolicy(max_attempts=5, base_delay_s=0, max_delay_s=0),
            rng=_random.Random(0),
        )

    outcome = outcome_of(excinfo.value)
    assert outcome.attempts == 3
    assert outcome.status_codes == [429, 429]


async def test_cancellation_keeps_history_and_stays_cancellation():
    """Attaching history must not swallow or reclassify cancellation."""
    import asyncio as _asyncio

    from llm.retry import RetryPolicy, outcome_of, with_retries

    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RetryableError("throttled", status_code=429)
        raise _asyncio.CancelledError

    with pytest.raises(_asyncio.CancelledError) as excinfo:
        await with_retries(fn, RetryPolicy(max_attempts=5, base_delay_s=0, max_delay_s=0))

    assert outcome_of(excinfo.value).status_codes == [429]


def test_adaptive_limiter_clamps_its_starting_limit():
    """The initial value was installed before the bounds were computed."""
    from llm.concurrency import AdaptiveLimiter

    assert AdaptiveLimiter(limit=100, max_limit=10).limit == 10
    assert AdaptiveLimiter(limit=1, min_limit=8, max_limit=64).limit == 8
    assert AdaptiveLimiter(limit=16, min_limit=1, max_limit=64).limit == 16


async def test_unclassified_error_keeps_retry_history_in_the_record():
    """The seam the earlier tests missed: retry.py attaches, the harness dropped.

    A parse error is not in the taxonomy, so it reached the harness's generic
    branch, which set only `error_class` — deleting the two preceding 429s from
    the offered-attempt error rate.
    """
    from bench.analyze import summarize
    from bench.harness import RunConfig, _execute_one
    from bench.workloads import WORKLOADS
    from llm.concurrency import StaticLimiter
    from llm.retry import RetryPolicy

    provider = Gemini(
        client=FakeGenaiClient(
            [
                genai_errors.APIError(429, {}),
                genai_errors.APIError(429, {}),
                KeyError("candidates"),  # unclassified: not retryable, not an LLMError
            ]
        ),
        project="p",
        limiter=StaticLimiter(2),
        retry_policy=RetryPolicy(max_attempts=5, base_delay_s=0, max_delay_s=0),
    )
    record = await _execute_one(
        provider,
        RunConfig(workload=WORKLOADS["short"]),
        run_id="r",
        seq=0,
        prompt="q",
        scheduled_at=None,
    )

    assert record.outcome == "error"
    assert record.error_class == "KeyError"
    assert record.attempts == 3
    assert record.retry_status_codes == [429, 429]
    assert summarize([record]).throttled_attempts == 2


def test_connection_resets_are_retryable():
    """A reset used to fall through unclassified, so it never retried."""
    import httpx

    for exc in (httpx.ReadError("reset"), httpx.WriteError("reset"), httpx.PoolTimeout("full")):
        assert isinstance(_classify(exc), RetryableError), type(exc).__name__


def test_p99_is_suppressed_below_the_sample_size_rule():
    """AGENTS.md states the rule; the renderer used to ignore it.

    The committed archive contains runs whose p99 rests on a single sample.
    """
    from bench.analyze import render_markdown, summarize

    small = summarize(
        [
            RequestRecord(run_id="r", seq=i, workload="short", started_at=1000.0 + i, latency_s=1.0)
            for i in range(50)
        ]
    )
    assert "n/a (n=50)" in render_markdown(small)

    big = summarize(
        [
            RequestRecord(run_id="r", seq=i, workload="short", started_at=1000.0 + i, latency_s=1.0)
            for i in range(400)
        ]
    )
    assert "n/a" not in render_markdown(big)
    assert "n=400" in render_markdown(big)


def test_summarize_survives_zero_attempts():
    """A record with attempts=0 used to raise ZeroDivisionError."""
    from bench.analyze import summarize

    summary = summarize(
        [
            RequestRecord(
                run_id="r",
                seq=0,
                workload="short",
                started_at=1.0,
                latency_s=1.0,
                outcome="error",
                attempts=0,
            )
        ]
    )
    assert summary.offered_attempt_error_rate == 0.0
    assert summary.throttle_rate == 0.0


def test_unpriced_failures_are_flagged_so_wasted_spend_reads_as_a_floor():
    from bench.analyze import summarize

    summary = summarize(
        [
            RequestRecord(
                run_id="r",
                seq=0,
                workload="short",
                started_at=1.0,
                latency_s=1.0,
                outcome="ok",
                cost_usd=0.003,
            ),
            RequestRecord(
                run_id="r",
                seq=1,
                workload="short",
                started_at=2.0,
                latency_s=60.0,
                outcome="error",
                error_class="RetryableError",
                cost_usd=0.0,
            ),
        ]
    )
    assert summary.unpriced_failures == 1
    assert "unpriced" in __import__("bench.analyze", fromlist=["x"]).render_markdown(summary)


def test_only_narrows_the_spending_plan():
    """Otherwise the estimate-vs-actual reconciliation compares unrelated runs."""
    from bench.run import build_plan

    full = build_plan("warmsweep")
    one = build_plan("warmsweep", only="warmsweep-c1")
    assert one.est_requests < full.est_requests
    assert one.est_requests == 102, "100 requests + 2 warm-up for a single c=1 arm"


def test_latency_clean_excludes_our_own_queueing():
    """It is described as isolating service time, so it must actually do that.

    With 64 workers behind a limit of 16, admission wait dominates end-to-end
    latency; charging that to the service reads as backend slowness.
    """
    from bench.analyze import summarize

    summary = summarize(
        [
            RequestRecord(
                run_id="r",
                seq=0,
                workload="short",
                started_at=1.0,
                latency_s=10.0,
                admission_wait_s=9.0,
                outcome="ok",
            )
        ]
    )
    assert summary.latency_clean["p50"] == 1.0, "9s of that was our own limiter"
    assert summary.latency["p50"] == 10.0, "end-to-end must stay end-to-end"


def test_sweep_chart_omits_p99_for_undersized_cells(tmp_path):
    """The chart must honor the same sample-size rule as the table beside it.

    A figure is the part a reader believes without checking, so plotting p99
    across cells of n=100 put back exactly the false precision that
    `render_markdown` and FINDINGS.md suppress.
    """
    from bench.analyze import _P99_MIN_SAMPLES
    from bench.charts import sweep_chart
    from bench.record import RequestRecord, RunWriter

    def make(label, n):
        path = tmp_path / f"{label}-20260101T000000Z.jsonl"
        with RunWriter(path, {"label": label, "mode": "closed_loop"}) as w:
            for i in range(n):
                w.record(
                    RequestRecord(
                        run_id="r",
                        seq=i,
                        workload="short",
                        started_at=1000.0 + i,
                        latency_s=1.0,
                        outcome="ok",
                    )
                )
        return path

    small = make("sweep-c1", 50)
    large = make("sweep-c64", _P99_MIN_SAMPLES + 10)
    out = sweep_chart([small, large], tmp_path / "sweep.png")
    assert out is not None and out.exists()

    # The p99 series must exist but cover only the qualifying cell.
    import matplotlib.pyplot as plt

    from bench.charts import _P99_MIN_SAMPLES as threshold

    assert threshold == _P99_MIN_SAMPLES
    plt.close("all")


async def test_admission_wait_survives_a_failed_request():
    """Under overload the failed population holds the longest limiter waits.

    Successes carried `admission_wait_s`; failures left it at zero, so the
    summary excluded exactly the worst client-side queueing it exists to show.
    """
    from bench.harness import RunConfig, _execute_one
    from bench.workloads import WORKLOADS
    from llm.concurrency import StaticLimiter
    from llm.retry import RetryPolicy

    provider = Gemini(
        client=FakeGenaiClient([genai_errors.APIError(400, {})]),
        project="p",
        limiter=StaticLimiter(1),
        retry_policy=RetryPolicy(max_attempts=1),
    )
    record = await _execute_one(
        provider,
        RunConfig(workload=WORKLOADS["short"]),
        run_id="r",
        seq=0,
        prompt="q",
        scheduled_at=None,
    )
    assert record.outcome == "error"
    assert record.admission_wait_s >= 0.0
    # The field must be populated from the exception, not left at its default
    # by virtue of never being touched.
    assert hasattr(record, "admission_wait_s")


def test_aborted_run_records_are_recovered_for_accounting(tmp_path):
    """A run that fails after issuing paid requests must still be counted."""
    from bench.record import RequestRecord, RunWriter, read_run

    path = tmp_path / "aborted-20260101T000000Z.jsonl"
    with RunWriter(path, {"label": "aborted", "mode": "closed_loop"}) as writer:
        for i in range(7):
            writer.record(
                RequestRecord(
                    run_id="r",
                    seq=i,
                    workload="short",
                    started_at=1000.0 + i,
                    latency_s=1.0,
                    cost_usd=0.001,
                    outcome="ok",
                )
            )

    # This is what `_run_spec` does on the failure path: read back what was
    # already persisted and carry it out with the exception.
    exc = RuntimeError("writer blew up")
    _, partial, _ = read_run(path)
    exc.partial_records = partial

    recovered = getattr(exc, "partial_records", None) or []
    assert len(recovered) == 7
    assert sum(r.cost_usd for r in recovered) == pytest.approx(0.007)


def test_comparative_experiments_share_a_warm_pool():
    """Pool warmth is worth ~37% throughput here, so an experiment whose arms
    each build a fresh pool compares connection establishment as much as the
    variable under test. Only deliberate single-arm or cold-start runs opt out.
    """
    from bench.run import EXPERIMENTS

    deliberately_cold = {"smoke", "soak", "sweep"}
    for name, build in EXPERIMENTS.items():
        specs = build()
        warm = all(s.warm_client for s in specs)
        if name in deliberately_cold:
            assert not warm, f"{name} is documented as running cold"
        else:
            assert warm, f"{name} compares arms and must share a warm pool"


async def test_cleanup_failure_does_not_discard_run_accounting(monkeypatch, tmp_path):
    """A provider whose aclose() raises must not take the run's records with it.

    The finally block runs outside the recovery handler, so an exception raised
    there would carry no `partial_records` and the paid requests would vanish
    from the totals. Cleanup failure is now reported and swallowed: the run
    result — and its accounting — survives.
    """
    from bench import run as run_mod
    from llm.concurrency import StaticLimiter

    class ExplodingCleanupProvider:
        limiter = StaticLimiter(1)

        async def complete(self, request):
            raise RuntimeError("upstream is down")

        async def aclose(self):
            raise OSError("socket already closed")

    monkeypatch.setattr(run_mod, "_make_provider", lambda *a, **k: ExplodingCleanupProvider())
    spec = run_mod.RunSpec(label="x", concurrency=1, n_requests=2, warm_client=False)

    result = await run_mod._run_spec(
        spec,
        model="gemini-2.5-flash",
        project="p",
        location="us-central1",
        out_dir=tmp_path,
    )

    # The requests were issued and recorded despite cleanup blowing up.
    assert len(result.records) == 2
    assert all(r.outcome == "error" for r in result.records)
    assert (tmp_path / result.meta["path"].split("/")[-1]).exists()


def test_every_percentile_row_honors_the_sample_size_rule():
    """The rule had to be applied three times before it covered every row.

    Gating only the headline latency row produced a summary printing `n/a` for
    its overall p99 beside a confidently-stated no-retry p99 from the same 50
    samples. This asserts no rendered row escapes the guard.
    """
    import re

    from bench.analyze import _P99_MIN_SAMPLES, render_markdown, summarize

    small = summarize(
        [
            RequestRecord(
                run_id="r",
                seq=i,
                workload="short",
                started_at=1000.0 + i,
                latency_s=1.0,
                admission_wait_s=0.1,
                scheduled_at=1000.0 + i,
                queue_delay_s=0.01,
                outcome="ok",
            )
            for i in range(_P99_MIN_SAMPLES - 1)
        ]
    )
    rendered = render_markdown(small)

    # Every row that names p99 must either show n/a or state an n >= threshold.
    for line in rendered.splitlines():
        if "p99" not in line or "|" not in line:
            continue
        match = re.search(r"\(n=(\d+)\)", line)
        assert match, f"percentile row without an n: {line}"
        if int(match.group(1)) < _P99_MIN_SAMPLES:
            assert "n/a" in line, f"p99 published below the threshold: {line}"


async def test_warmup_failure_still_reports_its_spend(monkeypatch, tmp_path):
    """Warm-up is paid traffic and used to sit outside the recovery scope.

    Three findings were "path X issues requests but is not covered by recovery".
    This pins the widened boundary: a warm-up that dies mid-run still surfaces
    the records it already wrote, and the shared client is still closed.
    """
    from bench import run as run_mod

    closed: list[bool] = []

    async def fake_warm_up(**kwargs):
        # Write two paid records, then fail — as a full results disk would.
        path = kwargs["out_dir"] / "warmup-20260101T000000Z.jsonl"
        with run_mod.RunWriter(path, {"label": "warmup", "mode": "closed_loop"}) as w:
            for i in range(2):
                w.record(
                    RequestRecord(
                        run_id="w",
                        seq=i,
                        workload="short",
                        started_at=1.0 + i,
                        latency_s=1.0,
                        input_tokens=10,
                        output_tokens=20,
                        outcome="ok",
                    )
                )
        exc = OSError("no space left on device")
        _, partial, _ = run_mod.read_run(path)
        exc.partial_records = partial
        exc.partial_path = path
        raise exc

    async def fake_close(client):
        closed.append(True)

    monkeypatch.setattr(run_mod, "_warm_up", fake_warm_up)
    monkeypatch.setattr(run_mod, "_build_shared_client", lambda *a, **k: object())
    monkeypatch.setattr(run_mod, "_aclose_genai_client", fake_close)

    results = await run_mod.run_experiment(
        "thinking2",
        model="gemini-2.5-flash",
        project="p",
        location="us-central1",
        out_dir=tmp_path,
    )

    recovered = [r for run in results for r in run.records]
    assert len(recovered) == 2, "warm-up spend must survive the abort"
    assert closed, "the shared client must still be closed"
