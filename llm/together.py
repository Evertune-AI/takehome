"""Together provider, migrated onto the reshaped interface.

⚠️ **Not verified against the live API.** No Together API key was available for
this exercise, so this provider is covered by mocked unit tests only. The
migration is mechanical and the mapping is pinned by `tests/test_together.py`,
but it has not been exercised end-to-end.

One behavioral change was made deliberately: the original sent the user turn
*before* the system turn. Chat APIs in this family are trained with the system
turn first, and most serving stacks treat leading position as meaningful, so
the original ordering was most likely an accident rather than an intent. It is
corrected here and called out in the write-up rather than changed silently.
"""

from __future__ import annotations

import os
import time
from contextlib import suppress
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
    """Together-hosted chat provider, migrated onto the reshaped interface."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        limiter: Limiter | None = None,
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
    ) -> None:
        """Build a provider. Pass `client` to inject a fake and avoid needing a key."""
        super().__init__(limiter if limiter is not None else StaticLimiter(100))
        self._model = model or os.getenv("TOGETHER_MODEL")
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = client or AsyncTogether(api_key=api_key or os.getenv("TOGETHER_API_KEY"))

    @property
    def model(self) -> str | None:
        """The configured model id, if one was set."""
        return self._model

    async def complete(self, request: CompletionRequest) -> Completion:
        """Generate one completion, rejecting capabilities this provider lacks."""
        # Fail loudly on capabilities this provider does not have. Silently
        # dropping them would let a streaming experiment compare a streamed
        # Gemini against a non-streamed Together and report the difference as a
        # provider characteristic.
        if request.stream:
            raise TerminalError("Together provider does not implement streaming")
        if request.reasoning_tokens:
            raise TerminalError(
                "Together provider has no reasoning-budget control; "
                f"got reasoning_tokens={request.reasoning_tokens}"
            )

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
            """One try, with vendor exceptions mapped onto the shared taxonomy."""
            try:
                return await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=request.temperature,
                    max_tokens=request.max_output_tokens,
                    logprobs=1,
                )
            except Exception as exc:
                _reraise(exc)

        async with self._limiter.slot():
            admitted = time.perf_counter()
            try:
                response, outcome = await with_retries(
                    attempt,
                    self._retry_policy,
                    # 429 only: transport failures are frequently client-side under
                    # load, and treating them as backend congestion makes the
                    # limiter throttle itself in response to its own exhaustion.
                    on_retryable=lambda exc: (
                        self._limiter.on_throttle() if exc.status_code == 429 else None
                    ),
                    on_success=self._limiter.on_success,
                )
            except BaseException as exc:
                # See llm/gemini.py: failures hold the longest admission waits.
                with suppress(AttributeError):
                    exc.admission_wait_s = admitted - started
                raise

        choice = (getattr(response, "choices", None) or [None])[0]
        message = getattr(choice, "message", None)
        answer = getattr(message, "content", None) or None
        raw_reason = _enum_value(getattr(choice, "finish_reason", None))

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or 0

        finish_reason = _FINISH_REASON_MAP.get((raw_reason or "").lower(), FinishReason.OTHER)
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
            attempts=outcome.attempts,
            raw_finish_reason=raw_reason,
            retry_status_codes=tuple(outcome.status_codes),
            backoff_s=outcome.backoff_s,
            admission_wait_s=admitted - started,
        )

    async def aclose(self) -> None:
        """Release the client's transport resources."""
        close = getattr(self._client, "close", None)
        if close is None:
            return
        result = close()
        if hasattr(result, "__await__"):
            await result


def _enum_value(value: Any) -> str | None:
    """Unwrap an enum to its string value, or None if absent or empty."""
    if value is None:
        return None
    return str(getattr(value, "value", value) or "") or None


def _classify(exc: Exception) -> Exception:
    """Map a vendor exception onto the shared taxonomy by status code."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int):
        if status in _RETRYABLE_STATUS:
            return RetryableError(f"{status} {exc}", status_code=status)
        return TerminalError(f"{status} {exc}", status_code=status)
    return exc


def _reraise(exc: Exception) -> None:
    """Raise the classified form of `exc`, without making it its own cause."""
    mapped = _classify(exc)
    if mapped is exc:
        raise exc
    raise mapped from exc
