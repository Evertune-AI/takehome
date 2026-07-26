"""Together provider, migrated onto the reshaped interface.

⚠️ **Not verified against the live API.** No Together API key was available for
this exercise, so this provider is covered by mocked unit tests only. The
migration is mechanical and the mapping is pinned by `tests/test_together.py`,
but it has not been exercised end-to-end.

One behavioural change was made deliberately: the original sent the user turn
*before* the system turn. Chat APIs in this family are trained with the system
turn first, and most serving stacks treat leading position as meaningful, so
the original ordering was most likely an accident rather than an intent. It is
corrected here and called out in the write-up rather than changed silently.
"""

from __future__ import annotations

import os
import time
from typing import Any

from together import AsyncTogether
from together.types.chat.completion_create_params import (
    MessageChatCompletionSystemMessageParam,
    MessageChatCompletionUserMessageParam,
)

from llm.concurrency import Limiter, StaticLimiter
from llm.errors import RetryableError, TerminalError
from llm.llm import LLM
from llm.retry import RetryPolicy, with_retries
from llm.types import Completion, CompletionRequest, FinishReason, Usage

_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "stop": FinishReason.STOP,
    "eos": FinishReason.STOP,
    "length": FinishReason.MAX_TOKENS,
    "content_filter": FinishReason.BLOCKED,
}


class Together(LLM):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        limiter: Limiter | None = None,
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__(limiter if limiter is not None else StaticLimiter(100))
        self._model = model or os.getenv("TOGETHER_MODEL")
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = client or AsyncTogether(api_key=api_key or os.getenv("TOGETHER_API_KEY"))

    @property
    def model(self) -> str | None:
        return self._model

    async def complete(self, request: CompletionRequest) -> Completion:
        started = time.perf_counter()

        messages = []
        if request.system_prompt:
            messages.append(
                MessageChatCompletionSystemMessageParam(
                    role="system", content=request.system_prompt
                )
            )
        messages.append(
            MessageChatCompletionUserMessageParam(role="user", content=request.question)
        )

        async def attempt() -> Any:
            try:
                return await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=request.temperature,
                    max_tokens=request.max_output_tokens,
                    logprobs=1,
                )
            except Exception as exc:  # noqa: BLE001 - re-raised as our taxonomy
                raise _classify(exc) from exc

        async with self._limiter.slot():
            response, attempts = await with_retries(
                attempt,
                self._retry_policy,
                on_retryable=lambda _exc: self._limiter.on_throttle(),
                on_success=self._limiter.on_success,
            )

        choice = (getattr(response, "choices", None) or [None])[0]
        message = getattr(choice, "message", None)
        answer = getattr(message, "content", None) or None
        raw_reason = _enum_value(getattr(choice, "finish_reason", None))

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or 0

        finish_reason = _FINISH_REASON_MAP.get(
            (raw_reason or "").lower(), FinishReason.OTHER
        )
        if finish_reason is FinishReason.STOP and not answer:
            finish_reason = FinishReason.OTHER

        return Completion(
            answer=answer,
            usage=Usage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=getattr(usage, "total_tokens", None)
                or (prompt_tokens + completion_tokens),
            ),
            finish_reason=finish_reason,
            model=getattr(response, "model", None) or (self._model or "unknown"),
            latency_s=time.perf_counter() - started,
            attempts=attempts,
            raw_finish_reason=raw_reason,
        )

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is None:
            return
        result = close()
        if hasattr(result, "__await__"):
            await result


def _enum_value(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value) or "") or None


def _classify(exc: Exception) -> Exception:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int):
        if status in _RETRYABLE_STATUS:
            return RetryableError(f"{status} {exc}", status_code=status)
        return TerminalError(f"{status} {exc}", status_code=status)
    return exc
