import os
from typing import Any

from google import genai
from google.genai import types

from llm.llm import LLM

from .errors import GeminiResponseError, GeminiUsageMetadataError


class Gemini(LLM):
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        thinking_budget: int | None = None,
        max_output_tokens: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.__project = project or os.getenv("GOOGLE_CLOUD_PROJECT")
        if not self.__project:
            raise ValueError("GOOGLE_CLOUD_PROJECT must be set for Vertex AI")

        self.__location = location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        self.__model = model or os.getenv(
            "GOOGLE_VERTEX_MODEL",
            "gemini-2.5-flash",
        )
        if thinking_budget is not None and thinking_budget < -1:
            raise ValueError("thinking_budget must be -1, 0, or a positive integer")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        self.__thinking_budget = thinking_budget
        self.__max_output_tokens = max_output_tokens

        parallelism_value = os.getenv("VERTEX_PARALLELISM", "5")
        try:
            parallelism = int(parallelism_value)
        except ValueError as error:
            raise ValueError(
                "VERTEX_PARALLELISM must be a positive integer"
            ) from error
        if parallelism < 1:
            raise ValueError("VERTEX_PARALLELISM must be a positive integer")
        self.__parallelism = parallelism

        self.__client = (
            client
            if client is not None
            else genai.Client(
                vertexai=True,  # Select Vertex AI rather than the Gemini Developer API.
                project=self.__project,
                location=self.__location,
                http_options=types.HttpOptions(api_version="v1"),
            )
        )

    def parallelism(self) -> int:
        return self.__parallelism

    async def ask_generic_question(
        self,
        system_prompt: str,
        question: str,
        temperature: float,
    ) -> LLM.SimpleResponse:
        response = await self.__client.aio.models.generate_content(
            model=self.__model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                thinking_config=(
                    types.ThinkingConfig(thinking_budget=self.__thinking_budget)
                    if self.__thinking_budget is not None
                    else None
                ),
                max_output_tokens=self.__max_output_tokens,
            ),
        )

        answer = response.text
        candidates = getattr(response, "candidates", None) or ()
        has_unusable_finish_reason = any(
            candidate.finish_reason is not None
            and candidate.finish_reason != types.FinishReason.STOP
            for candidate in candidates
        )
        if answer is None or not answer.strip() or has_unusable_finish_reason:
            raise GeminiResponseError(response)
        if response.usage_metadata is None:
            raise GeminiUsageMetadataError(response)

        return LLM.SimpleResponse(
            answer=answer,
            input_tokens=response.usage_metadata.prompt_token_count or 0,
            output_tokens=response.usage_metadata.candidates_token_count or 0,
            thinking_tokens=response.usage_metadata.thoughts_token_count or 0,
        )
