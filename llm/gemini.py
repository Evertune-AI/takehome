import inspect
import os

import httpx
from google import genai
from google.genai import types

from llm import LLM


_BLOCKED_FINISH_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII"}
_HTTPX_DEFAULT_LIMITS: httpx.Limits = inspect.signature(httpx.AsyncClient.__init__).parameters["limits"].default
_REQUEST_TIMEOUT_MS = 60_000


def _http_options_for_parallelism(parallelism: int) -> types.HttpOptions:
    """Size the connection pool to exceed benchmark parallelism, ensuring measured
    limits come from Vertex rather than the client."""
    if parallelism > _HTTPX_DEFAULT_LIMITS.max_connections:
        max_connections = parallelism + 50
    else:
        max_connections = _HTTPX_DEFAULT_LIMITS.max_connections

    return types.HttpOptions(
        timeout=_REQUEST_TIMEOUT_MS,
        async_client_args={
            "limits": httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=_HTTPX_DEFAULT_LIMITS.max_keepalive_connections,
            )
        }
    )


class GeminiBlockedResponseError(Exception):
    def __init__(self, finish_reason, safety_ratings=None, input_tokens=0, output_tokens=0):
        self.finish_reason = finish_reason
        self.safety_ratings = safety_ratings
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        super().__init__(f"Gemini returned no content; finish_reason={finish_reason}")


class Gemini(LLM):
    def __init__(self, parallelism: int = 20):
        self.__client = genai.Client(
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT", "evertune-tests"),
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
            http_options=_http_options_for_parallelism(parallelism),
        )
        self.__model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.__parallelism = parallelism

    def parallelism(self):
        return self.__parallelism

    def model_name(self) -> str:
        return self.__model

    async def aclose(self) -> None:
        await self.__client.aio.aclose()

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

        response = await self.__client.aio.models.generate_content(
            model=self.__model,
            contents=question,
            config=config,
        )
        return self.__to_simple_response(response)

    def __to_simple_response(self, response) -> LLM.SimpleResponse:
        answer = response.text
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count or 0
        output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

        if answer is None:
            candidate = response.candidates[0] if response.candidates else None
            finish_reason = getattr(candidate, "finish_reason", None)
            finish_reason_name = getattr(finish_reason, "name", finish_reason)
            raise GeminiBlockedResponseError(
                finish_reason=finish_reason_name,
                safety_ratings=getattr(candidate, "safety_ratings", None),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        return LLM.SimpleResponse(
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
