"""Live integration checks against real Vertex.

Skipped unless `RUN_LIVE_TESTS=1`, because these cost money.

The point of these is narrow but important: the unit tests pin *our* mapping
rules against hand-built fakes, which by construction cannot notice the SDK
renaming a field or Vertex changing the shape of usage metadata. These assert
the handful of facts the entire cost model rests on, against the real service.

    RUN_LIVE_TESTS=1 ./venv/bin/python -m pytest -m live -q
"""

from __future__ import annotations

import os

import pytest

from llm.gemini import Gemini
from llm.types import CompletionRequest, FinishReason, ServingTier

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run live tests"
)


@pytest.fixture
async def provider():
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project:
        pytest.skip("GOOGLE_CLOUD_PROJECT not set")
    client = Gemini(project=project, location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.live
async def test_basic_completion(provider):
    completion = await provider.complete(
        CompletionRequest(
            question="Name exactly three running shoe brands, comma separated.",
            system_prompt="Answer with only the requested content.",
            temperature=0.0,
            max_output_tokens=128,
        )
    )

    assert completion.ok, f"finish_reason={completion.raw_finish_reason}"
    assert completion.usage.input_tokens > 0
    assert completion.usage.output_tokens > 0
    assert completion.latency_s > 0


@pytest.mark.live
async def test_token_accounting_reconciles_against_the_reported_total(provider):
    """The load-bearing assumption of the entire cost model.

    We report `output_tokens = candidates + thoughts`. That is only correct if
    Vertex reports them as disjoint counters. If a future SDK version folds
    thoughts into candidates, this assertion fails loudly here instead of
    silently doubling every cost number in the write-up.
    """
    completion = await provider.complete(
        CompletionRequest(
            question="What is 17 * 23? Show your reasoning briefly.",
            temperature=0.0,
            max_output_tokens=512,
            reasoning_tokens=512,
        )
    )

    usage = completion.usage
    assert usage.reasoning_tokens > 0, "asked for thinking and got none"
    assert usage.output_tokens == usage.visible_output_tokens + usage.reasoning_tokens
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens, (
        f"prompt({usage.input_tokens}) + candidates({usage.visible_output_tokens}) + "
        f"thoughts({usage.reasoning_tokens}) != total({usage.total_tokens}); "
        "the reporting shape changed and the cost model needs revisiting"
    )


@pytest.mark.live
async def test_thinking_disabled_spends_no_reasoning_tokens(provider):
    completion = await provider.complete(
        CompletionRequest(question="Say OK.", temperature=0.0, reasoning_tokens=0)
    )
    assert completion.usage.reasoning_tokens == 0


@pytest.mark.live
async def test_serving_tier_is_reported(provider):
    """Confirms we are on the shared pool rather than reserved capacity —
    the premise behind treating 429s as structural rather than exceptional."""
    completion = await provider.complete(
        CompletionRequest(question="Say OK.", temperature=0.0, max_output_tokens=32)
    )
    assert completion.serving_tier is not ServingTier.UNKNOWN
    assert completion.serving_tier is ServingTier.ON_DEMAND


@pytest.mark.live
async def test_tight_budget_with_thinking_yields_no_text(provider):
    """The failure mode a status-code check cannot see: HTTP 200, MAX_TOKENS,
    no answer, because thinking consumed the entire output allowance."""
    completion = await provider.complete(
        CompletionRequest(
            question="Explain the competitive dynamics of the running shoe market.",
            temperature=0.0,
            max_output_tokens=32,
            reasoning_tokens=-1,
        )
    )

    assert completion.finish_reason is FinishReason.MAX_TOKENS
    # The point of this test is the *no text* part. `ok` is False for any
    # MAX_TOKENS completion whether or not text came back, so asserting it alone
    # would still pass if Vertex began returning a partial answer here — which
    # is exactly the response-shape change worth learning about loudly.
    assert completion.answer is None, (
        f"expected no visible text, got {completion.answer!r}; "
        "the HTTP-200-with-no-answer shape this pins may have changed"
    )
    assert not completion.ok
    assert completion.usage.output_tokens > 0, "billed despite returning nothing usable"


@pytest.mark.live
async def test_streaming_reports_ttft(provider):
    """TTFT is measured from the first chunk carrying *visible* text.

    The generous token cap and the terse system instruction are both load
    bearing: without them 2.5 Flash writes a preamble and an explanation for a
    five-item list, blows past a small cap, and the run ends in MAX_TOKENS —
    which is a real behavior worth knowing but not what this test is for.
    """
    completion = await provider.complete(
        CompletionRequest(
            question="List five outdoor jacket brands.",
            system_prompt="Reply with only a bare numbered list. No preamble, no explanation.",
            temperature=0.0,
            max_output_tokens=1024,
            stream=True,
        )
    )

    assert completion.ok, f"finish_reason={completion.raw_finish_reason}"
    assert completion.ttft_s is not None
    assert completion.ttft_s <= completion.latency_s


@pytest.mark.live
async def test_streaming_reassembles_text_across_chunks(provider):
    """The merged response must carry the whole answer, not just the last chunk.

    Vertex puts usage metadata and the finish reason on the final chunk while
    text arrives spread across all of them, so a naive "return the last chunk"
    fold loses the answer and keeps the accounting.
    """
    completion = await provider.complete(
        CompletionRequest(
            question="Count from 1 to 20, comma separated.",
            system_prompt="Reply with only the requested content.",
            temperature=0.0,
            max_output_tokens=1024,
            stream=True,
        )
    )

    assert completion.ok
    assert "20" in (completion.answer or ""), "the tail of the stream was dropped"
    assert completion.usage.output_tokens > 0, "the accounting from the final chunk was dropped"
