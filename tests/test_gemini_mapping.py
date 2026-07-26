"""Response mapping — the rules that decide whether the numbers are honest."""

from __future__ import annotations

import pytest
from google.genai import errors as genai_errors

from conftest import FakeGenaiClient, gemini_response
from llm.concurrency import StaticLimiter
from llm.errors import ContentBlockedError, RetryableError, TerminalError
from llm.gemini import Gemini
from llm.retry import RetryPolicy
from llm.types import CompletionRequest, FinishReason, ServingTier


def make_provider(responses, **kwargs) -> Gemini:
    return Gemini(
        client=FakeGenaiClient(responses),
        project="test-project",
        limiter=StaticLimiter(4),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0, max_delay_s=0),
        **kwargs,
    )


async def test_thinking_tokens_are_billed_as_output():
    """The core accounting rule.

    Vertex reports thinking separately from visible output, but bills both at
    the output rate. Reading only `candidates_token_count` — which is the
    obvious thing to do, and what at least one other integration does — under-
    reports the bill by whatever the model chose to think, which is unbounded
    and per-request variable.
    """
    provider = make_provider(
        [gemini_response(candidates_tokens=40, thoughts_tokens=560, prompt_tokens=100)]
    )
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.usage.output_tokens == 600, "must include thinking tokens"
    assert completion.usage.reasoning_tokens == 560
    assert completion.usage.visible_output_tokens == 40
    assert completion.usage.input_tokens == 100


async def test_thought_parts_are_excluded_from_the_answer():
    provider = make_provider(
        [gemini_response(text="the answer", thought_parts=["let me think..."])]
    )
    completion = await provider.complete(CompletionRequest(question="q"))
    assert completion.answer == "the answer"


async def test_max_tokens_with_no_text_is_empty_not_success():
    """Thinking consumed the entire output budget: HTTP 200, no answer."""
    provider = make_provider(
        [gemini_response(text=None, finish_reason="MAX_TOKENS", thoughts_tokens=64)]
    )
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.answer is None
    assert completion.finish_reason is FinishReason.MAX_TOKENS
    assert not completion.ok
    with pytest.raises(ContentBlockedError):
        _ = completion.text


async def test_truncated_answer_is_distinguished_from_empty():
    provider = make_provider([gemini_response(text="partial", finish_reason="MAX_TOKENS")])
    completion = await provider.complete(CompletionRequest(question="q"))

    from bench.record import outcome_for

    assert outcome_for(completion) == "truncated"
    assert completion.answer == "partial"


@pytest.mark.parametrize(
    "raw", ["SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"]
)
async def test_content_policy_variants_collapse_to_blocked(raw: str):
    provider = make_provider([gemini_response(text=None, finish_reason=raw)])
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.finish_reason is FinishReason.BLOCKED
    assert completion.raw_finish_reason == raw, "vendor detail must survive"
    assert not completion.ok


async def test_prompt_level_block_has_no_candidate():
    """A rejected prompt yields no candidate at all, only prompt_feedback."""
    provider = make_provider(
        [gemini_response(text=None, finish_reason=None, block_reason="SAFETY")]
    )
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.finish_reason is FinishReason.BLOCKED
    assert completion.raw_finish_reason == "PROMPT_SAFETY"


async def test_stop_with_empty_text_is_not_ok():
    """STOP plus no text is not a success; it would put an empty string in
    front of a user."""
    provider = make_provider([gemini_response(text=None, finish_reason="STOP")])
    completion = await provider.complete(CompletionRequest(question="q"))

    assert not completion.ok
    assert completion.finish_reason is FinishReason.OTHER


async def test_serving_tier_is_captured():
    provider = make_provider([gemini_response(traffic_type="ON_DEMAND")])
    completion = await provider.complete(CompletionRequest(question="q"))
    assert completion.serving_tier is ServingTier.ON_DEMAND


async def test_served_model_version_is_recorded_not_the_alias():
    """We request an alias; Vertex serves a pinned version. Record what served."""
    provider = make_provider([gemini_response(model_version="gemini-2.5-flash-002")])
    completion = await provider.complete(CompletionRequest(question="q"))
    assert completion.model == "gemini-2.5-flash-002"


async def test_system_prompt_becomes_system_instruction_not_a_message():
    provider = make_provider([gemini_response()])
    await provider.complete(CompletionRequest(question="q", system_prompt="be terse"))

    call = provider._client.calls[0]
    assert call["config"].system_instruction == "be terse"
    assert call["contents"] == "q", "the system prompt must not be folded into contents"


async def test_thinking_defaults_to_disabled():
    provider = make_provider([gemini_response()])
    await provider.complete(CompletionRequest(question="q"))
    assert provider._client.calls[0]["config"].thinking_config.thinking_budget == 0


async def test_per_request_reasoning_budget_overrides_the_default():
    provider = make_provider([gemini_response()], thinking_budget=0)
    await provider.complete(CompletionRequest(question="q", reasoning_tokens=-1))
    assert provider._client.calls[0]["config"].thinking_config.thinking_budget == -1


async def test_429_is_retried_and_attempts_are_reported():
    provider = make_provider(
        [
            genai_errors.APIError(429, {"error": {"message": "quota"}}),
            gemini_response(),
        ]
    )
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.ok
    assert completion.attempts == 2, "a hidden retry is a lie in the latency numbers"


async def test_400_is_terminal_and_not_retried():
    client_responses = [
        genai_errors.APIError(400, {"error": {"message": "bad request"}}),
        gemini_response(),
    ]
    provider = make_provider(client_responses)

    with pytest.raises(TerminalError):
        await provider.complete(CompletionRequest(question="q"))
    assert len(provider._client.calls) == 1, "terminal errors must not burn quota"


async def test_exhausted_retries_raise_retryable():
    provider = make_provider(
        [genai_errors.APIError(503, {"error": {"message": "unavailable"}}) for _ in range(5)]
    )
    with pytest.raises(RetryableError):
        await provider.complete(CompletionRequest(question="q"))
