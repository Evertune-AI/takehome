from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.errors import ServerError

from llm.gemini import _HTTPX_DEFAULT_LIMITS, Gemini, GeminiBlockedResponseError


def make_response(text="hello", prompt_tokens=10, candidates_tokens=5, thoughts_tokens=0,
                   finish_reason=None, safety_ratings=None):
    candidate = SimpleNamespace(
        finish_reason=SimpleNamespace(name=finish_reason) if finish_reason else None,
        safety_ratings=safety_ratings,
    )
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=candidates_tokens,
        thoughts_token_count=thoughts_tokens,
    )
    return SimpleNamespace(text=text, candidates=[candidate], usage_metadata=usage)


@pytest.fixture
def gemini_with_mock_client():
    with patch("llm.gemini.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock()
        mock_client_cls.return_value = mock_client
        yield Gemini(), mock_client


@pytest.mark.asyncio
async def test_sums_candidates_and_thoughts_tokens_into_output_tokens(gemini_with_mock_client):
    gemini, mock_client = gemini_with_mock_client
    mock_client.aio.models.generate_content.return_value = make_response(
        text="hi", prompt_tokens=10, candidates_tokens=5, thoughts_tokens=3
    )

    result = await gemini.ask_generic_question("sys", "question", 0.5)

    assert result.answer == "hi"
    assert result.input_tokens == 10
    assert result.output_tokens == 8


@pytest.mark.asyncio
async def test_safety_blocked_response_raises_dedicated_error(gemini_with_mock_client):
    gemini, mock_client = gemini_with_mock_client
    mock_client.aio.models.generate_content.return_value = make_response(text=None, finish_reason="SAFETY")

    with pytest.raises(GeminiBlockedResponseError) as exc_info:
        await gemini.ask_generic_question("sys", "question", 0.5)

    assert exc_info.value.finish_reason == "SAFETY"


@pytest.mark.asyncio
async def test_failed_request_propagates_immediately_no_retry(gemini_with_mock_client):
    gemini, mock_client = gemini_with_mock_client
    error = ServerError(503, {"message": "unavailable"})
    mock_client.aio.models.generate_content.side_effect = error

    with pytest.raises(ServerError):
        await gemini.ask_generic_question("sys", "q", 0.0)

    assert mock_client.aio.models.generate_content.call_count == 1


@pytest.mark.asyncio
async def test_aclose_delegates_to_underlying_async_client(gemini_with_mock_client):
    gemini, mock_client = gemini_with_mock_client
    mock_client.aio.aclose = AsyncMock()

    await gemini.aclose()

    mock_client.aio.aclose.assert_awaited_once()


def test_http_options_use_httpx_default_pool_below_default_parallelism():
    with patch("llm.gemini.genai.Client") as mock_client_cls:
        Gemini(parallelism=_HTTPX_DEFAULT_LIMITS.max_connections // 2)

        _, kwargs = mock_client_cls.call_args
        limits = kwargs["http_options"].async_client_args["limits"]
        assert limits.max_connections == _HTTPX_DEFAULT_LIMITS.max_connections
        assert limits.max_keepalive_connections == _HTTPX_DEFAULT_LIMITS.max_keepalive_connections


def test_http_options_raise_pool_above_default_parallelism():
    with patch("llm.gemini.genai.Client") as mock_client_cls:
        parallelism = _HTTPX_DEFAULT_LIMITS.max_connections + 50
        Gemini(parallelism=parallelism)

        _, kwargs = mock_client_cls.call_args
        limits = kwargs["http_options"].async_client_args["limits"]
        assert limits.max_connections == parallelism + 50
        assert limits.max_keepalive_connections == _HTTPX_DEFAULT_LIMITS.max_keepalive_connections
