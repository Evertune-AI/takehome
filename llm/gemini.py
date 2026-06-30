import os

from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError, ServerError

from llm import LLM
from llm.errors import (
    LLMAuthenticationError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServerError,
)
from llm.retry import with_retries

PROVIDER = "gemini"
DEFAULT_MAX_OUTPUT_TOKENS = 8192


def _translate_error(e: APIError) -> Exception:
    status = e.status or ""
    msg = str(e)

    if isinstance(e, ServerError):
        return LLMServerError(msg, PROVIDER)

    if isinstance(e, ClientError):
        if status == "RESOURCE_EXHAUSTED" or "429" in msg:
            return LLMRateLimitError(msg, PROVIDER)
        if status == "UNAUTHENTICATED" or status == "PERMISSION_DENIED":
            return LLMAuthenticationError(msg, PROVIDER)
        return LLMInvalidRequestError(msg, PROVIDER)

    return LLMServerError(msg, PROVIDER)


class Gemini(LLM):
    def __init__(
        self,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_retries: int = 3,
    ):
        self._client = genai.Client(
            vertexai=True,
            project=project or os.getenv("GOOGLE_CLOUD_PROJECT", "evertune-tests"),
            location=location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        )
        self._model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._max_output_tokens = max_output_tokens
        self._max_retries = max_retries

    def parallelism(self):
        return 200

    async def ask_generic_question(
        self, system_prompt: str, question: str, temperature: float
    ) -> LLM.SimpleResponse:
        async def _call():
            try:
                return await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=question,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        max_output_tokens=self._max_output_tokens,
                    ),
                )
            except APIError as e:
                raise _translate_error(e) from e

        response = await with_retries(_call, max_retries=self._max_retries)

        usage = response.usage_metadata
        return LLM.SimpleResponse(
            answer=response.text,
            input_tokens=usage.prompt_token_count,
            output_tokens=usage.candidates_token_count,
        )
