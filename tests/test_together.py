"""Together provider after the migration.

⚠️ Mocked only. No Together API key was available, so this pins the mapping and
the interface conformance but proves nothing about the live API.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from llm.concurrency import StaticLimiter
from llm.errors import RetryableError, TerminalError
from llm.retry import RetryPolicy
from llm.together import Together
from llm.types import CompletionRequest, FinishReason


def together_response(
    *, content: str | None = "answer", finish_reason: str = "stop",
    prompt_tokens: int = 12, completion_tokens: int = 34,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model="meta-llama/Llama-3-70b",
    )


class FakeTogetherClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0) if self._responses else together_response()
        if isinstance(item, BaseException):
            raise item
        return item


def make_provider(responses) -> Together:
    return Together(
        client=FakeTogetherClient(responses),
        model="test-model",
        limiter=StaticLimiter(4),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0, max_delay_s=0),
    )


async def test_maps_usage_and_answer():
    provider = make_provider([together_response()])
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.answer == "answer"
    assert completion.usage.input_tokens == 12
    assert completion.usage.output_tokens == 34
    assert completion.finish_reason is FinishReason.STOP
    assert completion.ok


async def test_system_prompt_comes_first():
    """Behavioural change from the original, which sent the user turn first.

    Chat models in this family are trained with the system turn leading, so the
    original ordering was most likely accidental. Flagged rather than silent.
    """
    provider = make_provider([together_response()])
    await provider.complete(CompletionRequest(question="q", system_prompt="be terse"))

    messages = provider._client.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


async def test_system_prompt_omitted_when_absent():
    provider = make_provider([together_response()])
    await provider.complete(CompletionRequest(question="q"))

    messages = provider._client.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["user"]


async def test_length_finish_reason_maps_to_max_tokens():
    provider = make_provider([together_response(finish_reason="length")])
    completion = await provider.complete(CompletionRequest(question="q"))
    assert completion.finish_reason is FinishReason.MAX_TOKENS


async def test_content_filter_maps_to_blocked():
    provider = make_provider([together_response(content=None, finish_reason="content_filter")])
    completion = await provider.complete(CompletionRequest(question="q"))

    assert completion.finish_reason is FinishReason.BLOCKED
    assert completion.answer is None
    assert not completion.ok


async def test_429_is_retried():
    error = Exception("rate limited")
    error.status_code = 429
    provider = make_provider([error, together_response()])

    completion = await provider.complete(CompletionRequest(question="q"))
    assert completion.attempts == 2


async def test_401_is_terminal():
    error = Exception("unauthorized")
    error.status_code = 401
    provider = make_provider([error, together_response()])

    with pytest.raises(TerminalError):
        await provider.complete(CompletionRequest(question="q"))
    assert len(provider._client.calls) == 1


async def test_legacy_shim_still_works():
    """The original call signature must keep working across the refactor."""
    provider = make_provider([together_response()])
    response = await provider.ask_generic_question("sys", "q", 0.7)

    assert isinstance(response, type(provider).SimpleResponse)
    assert response.answer == "answer"
    assert response.input_tokens == 12
    assert response.output_tokens == 34


async def test_legacy_shim_raises_rather_than_returning_none():
    """`SimpleResponse.answer` is annotated `str`. Handing back `None` under
    that annotation is precisely how blocked responses get counted as
    successes downstream."""
    from llm.errors import ContentBlockedError

    provider = make_provider([together_response(content=None, finish_reason="content_filter")])
    with pytest.raises(ContentBlockedError):
        await provider.ask_generic_question("sys", "q", 0.0)


async def test_parallelism_reflects_the_limiter():
    provider = make_provider([together_response()])
    assert provider.parallelism() == 4
