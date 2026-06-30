from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.errors import ClientError, ServerError

from llm import LLM, LLMInvalidRequestError, LLMRateLimitError, LLMServerError, LLMAuthenticationError
from llm.gemini import Gemini


def _make_mock_response(text="Hello", prompt_tokens=10, output_tokens=5):
    response = MagicMock()
    response.text = text
    response.usage_metadata.prompt_token_count = prompt_tokens
    response.usage_metadata.candidates_token_count = output_tokens
    return response


class TestGeminiInit:
    @patch("llm.gemini.genai.Client")
    def test_uses_defaults_when_no_args(self, mock_client_cls):
        g = Gemini()
        mock_client_cls.assert_called_once_with(
            vertexai=True,
            project="evertune-tests",
            location="us-central1",
        )
        assert g._model == "gemini-2.5-flash"

    @patch("llm.gemini.genai.Client")
    def test_uses_explicit_args(self, mock_client_cls):
        g = Gemini(project="my-proj", location="europe-west1", model="gemini-2.0-flash")
        mock_client_cls.assert_called_once_with(
            vertexai=True,
            project="my-proj",
            location="europe-west1",
        )
        assert g._model == "gemini-2.0-flash"

    @patch("llm.gemini.genai.Client")
    def test_uses_env_vars(self, mock_client_cls, monkeypatch):
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "asia-east1")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-custom")
        g = Gemini()
        mock_client_cls.assert_called_once_with(
            vertexai=True,
            project="env-proj",
            location="asia-east1",
        )
        assert g._model == "gemini-custom"


class TestGeminiParallelism:
    @patch("llm.gemini.genai.Client")
    def test_returns_200(self, mock_client_cls):
        g = Gemini()
        assert g.parallelism() == 200


class TestAskGenericQuestion:
    @pytest.fixture
    def gemini(self):
        with patch("llm.gemini.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            g = Gemini()
            yield g, mock_client

    async def test_returns_simple_response(self, gemini):
        g, mock_client = gemini
        mock_response = _make_mock_response("Paris", 15, 3)
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        result = await g.ask_generic_question(
            system_prompt="Be helpful.",
            question="What is the capital of France?",
            temperature=0.5,
        )

        assert isinstance(result, LLM.SimpleResponse)
        assert result.answer == "Paris"
        assert result.input_tokens == 15
        assert result.output_tokens == 3

    async def test_passes_params_to_api(self, gemini):
        g, mock_client = gemini
        mock_response = _make_mock_response()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        await g.ask_generic_question(
            system_prompt="You are a poet.",
            question="Write a haiku.",
            temperature=0.9,
        )

        call_kwargs = mock_client.aio.models.generate_content.call_args
        assert call_kwargs.kwargs["model"] == "gemini-2.5-flash"
        assert call_kwargs.kwargs["contents"] == "Write a haiku."
        config = call_kwargs.kwargs["config"]
        assert config.system_instruction == "You are a poet."
        assert config.temperature == 0.9
        assert config.max_output_tokens == 8192

    async def test_custom_max_output_tokens(self):
        with patch("llm.gemini.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            g = Gemini(max_output_tokens=2048)
            mock_response = _make_mock_response()
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            await g.ask_generic_question("test", "test", 0.0)

            config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
            assert config.max_output_tokens == 2048

    async def test_non_api_error_propagates_unchanged(self, gemini):
        g, mock_client = gemini
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=RuntimeError("unexpected")
        )

        with pytest.raises(RuntimeError, match="unexpected"):
            await g.ask_generic_question("test", "test", 0.0)


class TestGeminiErrorTranslation:
    @pytest.fixture
    def gemini(self):
        with patch("llm.gemini.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            g = Gemini(max_retries=0)
            yield g, mock_client

    async def test_invalid_request_becomes_llm_invalid_request(self, gemini):
        g, mock_client = gemini
        error = ClientError(400, {"error": {"message": "bad input", "code": 400, "status": "INVALID_ARGUMENT"}})
        mock_client.aio.models.generate_content = AsyncMock(side_effect=error)

        with pytest.raises(LLMInvalidRequestError) as exc_info:
            await g.ask_generic_question("test", "test", 0.0)
        assert exc_info.value.provider == "gemini"
        assert exc_info.value.__cause__ is error

    async def test_rate_limit_becomes_llm_rate_limit(self, gemini):
        g, mock_client = gemini
        error = ClientError(429, {"error": {"message": "quota exceeded", "code": 429, "status": "RESOURCE_EXHAUSTED"}})
        mock_client.aio.models.generate_content = AsyncMock(side_effect=error)

        with pytest.raises(LLMRateLimitError) as exc_info:
            await g.ask_generic_question("test", "test", 0.0)
        assert exc_info.value.provider == "gemini"

    async def test_auth_error_becomes_llm_authentication(self, gemini):
        g, mock_client = gemini
        error = ClientError(403, {"error": {"message": "forbidden", "code": 403, "status": "PERMISSION_DENIED"}})
        mock_client.aio.models.generate_content = AsyncMock(side_effect=error)

        with pytest.raises(LLMAuthenticationError):
            await g.ask_generic_question("test", "test", 0.0)

    async def test_server_error_becomes_llm_server_error(self, gemini):
        g, mock_client = gemini
        error = ServerError(503, {"error": {"message": "unavailable", "code": 503, "status": "UNAVAILABLE"}})
        mock_client.aio.models.generate_content = AsyncMock(side_effect=error)

        with pytest.raises(LLMServerError) as exc_info:
            await g.ask_generic_question("test", "test", 0.0)
        assert exc_info.value.provider == "gemini"


class TestGeminiIsLLM:
    @patch("llm.gemini.genai.Client")
    def test_inherits_from_llm(self, mock_client_cls):
        g = Gemini()
        assert isinstance(g, LLM)
