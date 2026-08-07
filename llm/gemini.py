import os
from google import genai
from google.genai import types
import asyncio
import random

from llm import LLM

_DEFAULT_TIMEOUT_SECONDS = 120

# Declaring this tool enables Google Search grounding, the model still decides
# per request whether to actually issue a search.
_SEARCH_TOOL = types.Tool(google_search=types.GoogleSearch())


class GeminiResponseError(RuntimeError):
    """The call succeeded at the HTTP level but produced no usable answer."""

    def __init__(self, message: str, reason: str | None = None):
        super().__init__(message)
        self.reason = reason


class ContentBlockedError(GeminiResponseError):
    """A responsible-AI or policy filter refused the prompt or the completion."""


class EmptyResponseError(GeminiResponseError):
    """No text for a non-policy reason -- token cap, or no candidate at all."""


# Terminal reasons meaning a policy filter stopped generation.
_BLOCKED_FINISH_REASONS = frozenset(
    {
        types.FinishReason.SAFETY,
        types.FinishReason.RECITATION,
        types.FinishReason.BLOCKLIST,
        types.FinishReason.PROHIBITED_CONTENT,
        types.FinishReason.SPII,
    }
)


class Gemini(LLM):
    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        grounded: bool = False,
        timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
        retries: int = 8,
    ):
        self._client = genai.Client(
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            location=os.getenv("GOOGLE_CLOUD_LOCATION"),
            http_options=types.HttpOptions(
                timeout=timeout_seconds * 1000,
                # 3 HTTP-level retries
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        ).aio
        if retries < 1:
            raise ValueError("Retries must be a positive number")
        self._retries = retries
        self._model = model_id
        self._tools = [_SEARCH_TOOL] if grounded else None

    async def ask_generic_question(
        self, simple_request: LLM.SimpleRequest
    ) -> LLM.SimpleResponse:
        for attempt in range(self._retries):
            response = await self._client.models.generate_content(
                model=self._model,
                contents=simple_request.question,
                config=types.GenerateContentConfig(
                    system_instruction=simple_request.system_prompt,
                    temperature=simple_request.temperature,
                    candidate_count=1,
                    tools=self._tools,
                ),
            )
            try:
                response_text = self._extract_text(response)
            except EmptyResponseError as e:
                last_error = e
                await asyncio.sleep(min(2**attempt, 60) * random.uniform(0.5, 1.5))
                continue

            usage = (
                response.usage_metadata or types.GenerateContentResponseUsageMetadata()
            )

            return LLM.SimpleResponse(
                answer=response_text,
                input_tokens=usage.prompt_token_count or 0,
                output_tokens=usage.candidates_token_count or 0,
                thinking_tokens=usage.thoughts_token_count or 0,
                tool_tokens=usage.tool_use_prompt_token_count or 0,
            )
        raise last_error

    @staticmethod
    def _extract_text(response) -> str:
        """Returns the LLM response text or raises on hitting errors (RAI/Thinking budget)"""
        rai_feedback = response.prompt_feedback
        if rai_feedback is not None and rai_feedback.block_reason is not None:
            raise ContentBlockedError(
                f"Blocked by RAI: {rai_feedback.block_reason.value}",
                reason=rai_feedback.block_reason.value,
            )
        candidates = response.candidates or []
        if not candidates:
            raise EmptyResponseError(
                "Model returned no candidates", reason="NO_CANDIDATES"
            )

        finish_reason = candidates[0].finish_reason
        if finish_reason in _BLOCKED_FINISH_REASONS:
            raise ContentBlockedError(
                f"Generation stopped by RAI: {finish_reason.value}",
                reason=finish_reason.value,
            )

        text = response.text
        if not text:
            reason = finish_reason.value if finish_reason else "NO_TEXT"
            raise EmptyResponseError(f"Model returned no text: {reason}", reason=reason)
        return text
