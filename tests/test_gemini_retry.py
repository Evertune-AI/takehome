import asyncio
from types import SimpleNamespace

import httpx
import pytest

from llm import LLM
from llm.gemini import Gemini, GeminiRequestError, GeminiUnavailable, MAX_ATTEMPTS


class FakeError(Exception):
    def __init__(self, code):
        super().__init__(f"fake error {code}")
        self.code = code


def a_response():
    return Gemini.Response(
        answer="ok", input_tokens=1, output_tokens=2,
        answer_tokens=2, thinking_tokens=0, finish_reason="FinishReason.STOP",
    )


def patch_attempts(monkeypatch, provider, outcomes):
    calls = []

    async def fake_attempt(system_prompt, question, temperature):
        calls.append(len(calls))
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(provider, "_Gemini__attempt", fake_attempt)
    monkeypatch.setattr("llm.gemini.asyncio.sleep", no_sleep)
    return calls


@pytest.mark.asyncio
async def test_retries_then_succeeds(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [FakeError(429), FakeError(429), a_response()])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.answer == "ok"
    assert calls == [0, 1, 2], "should have made three attempts"
    assert response.retries == 2, "recovered failures must be visible, not silent"


@pytest.mark.asyncio
async def test_does_not_retry_client_errors(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [FakeError(400), a_response()])

    with pytest.raises(GeminiRequestError):
        await provider.ask_generic_question("sys", "q", 1.0)

    assert calls == [0]


@pytest.mark.asyncio
async def test_retries_timeouts(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [asyncio.TimeoutError(), a_response()])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.retries == 1
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_retries_transport_errors(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [httpx.ReadError("connection died"), a_response()])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.retries == 1
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_gives_up_after_max_attempts(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [FakeError(429)] * MAX_ATTEMPTS)

    with pytest.raises(GeminiUnavailable):
        await provider.ask_generic_question("sys", "q", 1.0)

    assert len(calls) == MAX_ATTEMPTS, "must stop, not loop forever"


def test_backoff_grows_and_is_jittered():
    delays = [Gemini._Gemini__backoff_seconds(attempt) for attempt in range(4)]
    for attempt, delay in enumerate(delays):
        assert 0 <= delay <= 2 ** attempt

    samples = {Gemini._Gemini__backoff_seconds(3) for _ in range(20)}
    assert len(samples) > 1


def test_response_satisfies_the_base_contract():
    response = a_response()
    assert isinstance(response, LLM.SimpleResponse)
    assert response.output_tokens == response.answer_tokens + response.thinking_tokens


def sdk_response(text="an answer", answer_tokens=100, thoughts=50,
                 finish_reason="FinishReason.STOP", candidates=True):
    usage = SimpleNamespace(
        prompt_token_count=10,
        candidates_token_count=answer_tokens,
        thoughts_token_count=thoughts,
    )
    return SimpleNamespace(
        text=text,
        usage_metadata=usage,
        candidates=[SimpleNamespace(finish_reason=finish_reason)] if candidates else [],
    )


def patch_sdk(monkeypatch, provider, outcomes):
    calls = []

    async def fake_generate_content(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(provider._Gemini__client.aio.models, "generate_content", fake_generate_content)
    monkeypatch.setattr("llm.gemini.asyncio.sleep", no_sleep)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
async def test_retries_every_retryable_status(monkeypatch, code):
    provider = Gemini()
    calls = patch_sdk(monkeypatch, provider, [FakeError(code), sdk_response()])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.retries == 1, f"{code} should have been retried"
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [400, 401, 403, 404])
async def test_never_retries_client_errors(monkeypatch, code):
    provider = Gemini()
    calls = patch_sdk(monkeypatch, provider, [FakeError(code), sdk_response()])

    with pytest.raises(GeminiRequestError):
        await provider.ask_generic_question("sys", "q", 1.0)

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_sustained_rate_limiting_gives_up_with_growing_backoff(monkeypatch):
    provider = Gemini()
    slept = []

    async def record_sleep(seconds):
        slept.append(seconds)

    async def always_429(**kwargs):
        raise FakeError(429)

    monkeypatch.setattr(provider._Gemini__client.aio.models, "generate_content", always_429)
    monkeypatch.setattr("llm.gemini.asyncio.sleep", record_sleep)

    with pytest.raises(GeminiUnavailable):
        await provider.ask_generic_question("sys", "q", 1.0)

    assert len(slept) == MAX_ATTEMPTS - 1, "one sleep between each pair of attempts"
    for attempt, seconds in enumerate(slept):
        assert 0 <= seconds <= 2 ** attempt


@pytest.mark.asyncio
async def test_recovers_from_mixed_transient_failures(monkeypatch):
    provider = Gemini()
    calls = patch_sdk(monkeypatch, provider, [
        FakeError(429), FakeError(503), httpx.ReadError("socket died"), sdk_response(),
    ])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.answer == "an answer"
    assert response.retries == 3
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_truncated_answer_is_visible_not_silent(monkeypatch):
    provider = Gemini()
    patch_sdk(monkeypatch, provider, [sdk_response(finish_reason="FinishReason.MAX_TOKENS")])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.answer, "truncated responses still carry text"
    assert response.finish_reason == "FinishReason.MAX_TOKENS"


@pytest.mark.asyncio
async def test_safety_blocked_prompt_does_not_crash(monkeypatch):
    provider = Gemini()
    patch_sdk(monkeypatch, provider, [sdk_response(text=None, candidates=False)])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.finish_reason == "NO_CANDIDATES"
    assert response.answer is None


@pytest.mark.asyncio
async def test_output_tokens_are_the_billed_total(monkeypatch):
    provider = Gemini()
    patch_sdk(monkeypatch, provider, [sdk_response(answer_tokens=600, thoughts=1093)])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.answer_tokens == 600
    assert response.thinking_tokens == 1093
    assert response.output_tokens == 1693


@pytest.mark.asyncio
async def test_missing_thinking_count_is_treated_as_zero(monkeypatch):
    provider = Gemini()
    patch_sdk(monkeypatch, provider, [sdk_response(answer_tokens=42, thoughts=None)])

    response = await provider.ask_generic_question("sys", "q", 1.0)

    assert response.thinking_tokens == 0
    assert response.output_tokens == 42


@pytest.mark.asyncio
async def test_failures_are_distinguishable_and_keep_their_cause(monkeypatch):
    provider = Gemini()
    patch_attempts(monkeypatch, provider, [FakeError(429)] * MAX_ATTEMPTS)

    with pytest.raises(GeminiUnavailable) as transient:
        await provider.ask_generic_question("sys", "q", 1.0)

    assert transient.value.attempts == MAX_ATTEMPTS
    assert transient.value.code == 429, "underlying status stays available for logs"
    assert isinstance(transient.value.__cause__, FakeError), "original error preserved"

    patch_attempts(monkeypatch, provider, [FakeError(403)])

    with pytest.raises(GeminiRequestError) as permanent:
        await provider.ask_generic_question("sys", "q", 1.0)

    assert permanent.value.code == 403
    assert not isinstance(permanent.value, GeminiUnavailable), "must not look requeueable"


@pytest.mark.asyncio
async def test_unexpected_errors_are_not_dressed_up_as_api_errors(monkeypatch):
    provider = Gemini()
    calls = patch_attempts(monkeypatch, provider, [RuntimeError("Event loop is closed")])

    with pytest.raises(RuntimeError) as raised:
        await provider.ask_generic_question("sys", "q", 1.0)

    assert not isinstance(raised.value, GeminiRequestError)
    assert len(calls) == 1, "a bug in our code is not worth retrying"
