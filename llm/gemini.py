import asyncio
import os
import random
from dataclasses import dataclass
from typing import Optional

import httpx
from google import genai
from google.genai import types

from llm import LLM

RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})
RETRYABLE_EXCEPTIONS = (httpx.TransportError, asyncio.TimeoutError)

MAX_ATTEMPTS = 5
BASE_DELAY_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 120.0


MAX_CONNECTIONS = 1000


DEFAULT_PARALLELISM = 100


class GeminiError(Exception):
    def __init__(self, message, cause):
        super().__init__(message)
        self.cause = cause
        self.code = getattr(cause, "code", None)


class GeminiUnavailable(GeminiError):

    def __init__(self, attempts, cause):
        super().__init__(
            f"gave up after {attempts} attempts: {type(cause).__name__}: {cause}",
            cause,
        )
        self.attempts = attempts


class GeminiRequestError(GeminiError):

    def __init__(self, cause):
        super().__init__(f"{type(cause).__name__}: {cause}", cause)


class Gemini(LLM):
    @dataclass
    class Response(LLM.SimpleResponse):
        answer_tokens: int = 0
        thinking_tokens: int = 0
        finish_reason: str = ""
        retries: int = 0

    def __init__(
        self,
        thinking_budget: Optional[int] = None,
        seed: Optional[int] = None,
        parallelism: Optional[int] = None,
    ):
        self.__client = genai.Client(
            vertexai=True,
            project=os.getenv("VERTEX_PROJECT", "evertune-tests"),
            location=os.getenv("VERTEX_LOCATION", "us-central1"),
            http_options=types.HttpOptions(
                async_client_args={
                    "limits": httpx.Limits(
                        max_connections=MAX_CONNECTIONS,
                        max_keepalive_connections=MAX_CONNECTIONS,
                    )
                }
            ),
        )
        self.__model = os.getenv("VERTEX_MODEL", "gemini-2.5-flash")
        self.__thinking_budget = thinking_budget
        self.__seed = seed
        self.__parallelism = parallelism or int(os.getenv("VERTEX_PARALLELISM", DEFAULT_PARALLELISM))

    def parallelism(self):
        return self.__parallelism

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = await self.__attempt(system_prompt, question, temperature)
                response.retries = attempt
                return response
            except GeminiError:
                raise
            except Exception as error:
                if self.__is_retryable(error):
                    if attempt == MAX_ATTEMPTS - 1:
                        raise GeminiUnavailable(MAX_ATTEMPTS, error) from error
                    await asyncio.sleep(self.__backoff_seconds(attempt))
                    continue
                if isinstance(getattr(error, "code", None), int):
                    raise GeminiRequestError(error) from error
                raise

    @staticmethod
    def __is_retryable(error: Exception) -> bool:
        if isinstance(error, RETRYABLE_EXCEPTIONS):
            return True
        return getattr(error, "code", None) in RETRYABLE_CODES

    @staticmethod
    def __backoff_seconds(attempt: int) -> float:
        return BASE_DELAY_SECONDS * (2 ** attempt) * random.random()

    async def __attempt(self, system_prompt: str, question: str, temperature: float) -> "Gemini.Response":
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            seed=self.__seed,
        )
        if self.__thinking_budget is not None:
            config.thinking_config = types.ThinkingConfig(thinking_budget=self.__thinking_budget)

        response = await asyncio.wait_for(
            self.__client.aio.models.generate_content(
                model=self.__model,
                contents=question,
                config=config,
            ),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        usage = response.usage_metadata
        answer_tokens = usage.candidates_token_count or 0
        thinking_tokens = usage.thoughts_token_count or 0

        return Gemini.Response(
            answer=response.text,
            input_tokens=usage.prompt_token_count,
            output_tokens=answer_tokens + thinking_tokens,
            answer_tokens=answer_tokens,
            thinking_tokens=thinking_tokens,
            finish_reason=str(response.candidates[0].finish_reason) if response.candidates else "NO_CANDIDATES",
        )
