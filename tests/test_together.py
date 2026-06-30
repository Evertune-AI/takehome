from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from together.error import (
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from llm import LLMAuthenticationError, LLMInvalidRequestError, LLMRateLimitError, LLMServerError
from llm.together import Together


def _make_mock_error(cls):
    """Together SDK errors require an httpx Response in their constructor."""
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.headers = {}
    mock_response.text = "error"
    mock_response.json.return_value = {"error": {"message": "test error"}}
    return cls(message="test error", response=mock_response, body=None)


class TestTogetherErrorTranslation:
    @pytest.fixture
    def together(self):
        with patch.dict("os.environ", {"TOGETHER_API_KEY": "fake", "TOGETHER_MODEL": "fake-model"}):
            t = Together(max_retries=0)
            yield t

    async def test_rate_limit_becomes_llm_rate_limit(self, together):
        error = _make_mock_error(RateLimitError)
        with patch.object(together, "_Together__client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=error)
            with pytest.raises(LLMRateLimitError) as exc_info:
                await together.ask_generic_question("test", "test", 0.0)
            assert exc_info.value.provider == "together"
            assert exc_info.value.__cause__ is error

    async def test_auth_error_becomes_llm_authentication(self, together):
        error = _make_mock_error(AuthenticationError)
        with patch.object(together, "_Together__client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=error)
            with pytest.raises(LLMAuthenticationError):
                await together.ask_generic_question("test", "test", 0.0)

    async def test_server_error_becomes_llm_server_error(self, together):
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_response.headers = {}
        mock_response.text = "error"
        mock_response.json.return_value = {"error": {"message": "unavailable"}}
        error = BadRequestError(message="unavailable", response=mock_response, body=None)
        error.status_code = 503
        with patch.object(together, "_Together__client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=error)
            with pytest.raises(LLMServerError):
                await together.ask_generic_question("test", "test", 0.0)

    async def test_bad_request_becomes_llm_invalid_request(self, together):
        error = _make_mock_error(BadRequestError)
        with patch.object(together, "_Together__client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(side_effect=error)
            with pytest.raises(LLMInvalidRequestError):
                await together.ask_generic_question("test", "test", 0.0)
