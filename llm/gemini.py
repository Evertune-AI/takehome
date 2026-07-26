"""Gemini 2.5 Flash on Vertex AI (now "Gemini Enterprise Agent Platform").

Where this diverges from the Together provider, and why:

1. **System prompt is not a message.** Together takes it as a chat turn with
   ``role="system"``. Vertex has a dedicated ``system_instruction`` field on the
   generation config, and passing the system prompt as a user turn instead
   measurably changes behaviour. This is a genuine API-shape difference, not a
   stylistic one.

2. **Thinking is a first-class parameter, defaulted off.** 2.5 Flash is a
   reasoning model: left alone it spends an unbounded, per-request-variable
   number of thinking tokens, billed at the output rate, before emitting a
   single visible character. That variance is invisible in a latency histogram
   and shows up as an unexplained bimodal tail. Default ``thinking_budget=0``,
   overridable per request so the cost/quality trade can be measured rather
   than assumed.

3. **Empty responses are a normal outcome, not an exception.** Vertex returns
   HTTP 200 with no text in at least two routine cases: a safety/recitation
   block, and ``MAX_TOKENS`` reached while thinking (the budget is consumed
   before any visible output exists). Both are reported as a ``Completion``
   with ``answer=None`` and a typed ``finish_reason``.

4. **SDK-level retries are explicitly disabled.** ``google-genai`` ships a retry
   facility that is off when ``retry_options is None``, but a bare
   ``HttpRetryOptions()`` silently enables 5 attempts across 408/429/5xx. That
   would swallow throttling below our instrumentation and make a load test
   report a near-zero error rate while the backend was shedding load. Retries
   belong in ``llm.retry`` where they are counted.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from llm.concurrency import Limiter, StaticLimiter
from llm.errors import RetryableError, TerminalError
from llm.llm import LLM
from llm.retry import RetryPolicy, with_retries
from llm.types import (
    Completion,
    CompletionRequest,
    FinishReason,
    ServingTier,
    Usage,
)

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_LOCATION = "us-central1"
DEFAULT_TIMEOUT_S = 120.0

_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.MAX_TOKENS,
    # Every content-policy variant collapses to BLOCKED; the vendor string is
    # preserved on Completion.raw_finish_reason so nothing is lost.
    "SAFETY": FinishReason.BLOCKED,
    "RECITATION": FinishReason.BLOCKED,
    "BLOCKLIST": FinishReason.BLOCKED,
    "PROHIBITED_CONTENT": FinishReason.BLOCKED,
    "SPII": FinishReason.BLOCKED,
    "IMAGE_SAFETY": FinishReason.BLOCKED,
    "IMAGE_PROHIBITED_CONTENT": FinishReason.BLOCKED,
    "IMAGE_RECITATION": FinishReason.BLOCKED,
}

_TRAFFIC_TYPE_MAP: dict[str, ServingTier] = {
    "ON_DEMAND": ServingTier.ON_DEMAND,
    "ON_DEMAND_PRIORITY": ServingTier.ON_DEMAND_PRIORITY,
    "ON_DEMAND_FLEX": ServingTier.ON_DEMAND_FLEX,
    "PROVISIONED_THROUGHPUT": ServingTier.PROVISIONED,
}


class Gemini(LLM):
    """Vertex-hosted Gemini provider."""

    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        limiter: Limiter | None = None,
        retry_policy: RetryPolicy | None = None,
        thinking_budget: int | None = 0,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        client: Any | None = None,
    ) -> None:
        super().__init__(limiter if limiter is not None else StaticLimiter(32))
        self._project = project or os.getenv("GOOGLE_CLOUD_PROJECT")
        self._location = location or os.getenv("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION
        self._model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self._retry_policy = retry_policy or RetryPolicy()
        self._default_thinking_budget = thinking_budget

        if client is not None:
            # Injected for tests; avoids needing credentials to exercise mapping.
            self._client = client
        else:
            if not self._project:
                raise ValueError(
                    "project is required (pass project= or set GOOGLE_CLOUD_PROJECT)"
                )
            self._client = genai.Client(
                # `enterprise` is the current flag; `vertexai` is documented in
                # this SDK version as "Legacy flag for `enterprise`".
                enterprise=True,
                project=self._project,
                location=self._location,
                http_options=genai_types.HttpOptions(
                    timeout=int(timeout_s * 1000),  # SDK wants milliseconds
                    retry_options=None,  # see module docstring — deliberate
                ),
            )

    @property
    def model(self) -> str:
        return self._model

    async def aclose(self) -> None:
        aio = getattr(self._client, "aio", None)
        close = getattr(aio, "close", None) or getattr(self._client, "close", None)
        if close is None:
            return
        result = close()
        if asyncio.iscoroutine(result):
            await result

    # ------------------------------------------------------------------ config

    def _build_config(self, request: CompletionRequest) -> genai_types.GenerateContentConfig:
        budget = (
            request.reasoning_tokens
            if request.reasoning_tokens is not None
            else self._default_thinking_budget
        )

        thinking_config = None
        if budget is not None:
            thinking_config = genai_types.ThinkingConfig(
                thinking_budget=budget,
                # Thought summaries would otherwise arrive as extra parts that
                # must be filtered out of the answer; keeping them off means the
                # visible text is unambiguous.
                include_thoughts=False,
            )
        if level := request.extra.get("thinking_level"):
            thinking_config = genai_types.ThinkingConfig(thinking_level=level)

        return genai_types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            thinking_config=thinking_config,
        )

    # ----------------------------------------------------------------- request

    async def complete(self, request: CompletionRequest) -> Completion:
        config = self._build_config(request)
        started = time.perf_counter()

        async with self._limiter.slot():
            call = self._stream_once if request.stream else self._call_once

            async def attempt() -> tuple[Any, float | None]:
                return await call(request, config)

            (response, ttft_s), attempts = await with_retries(
                attempt,
                self._retry_policy,
                on_retryable=lambda _exc: self._limiter.on_throttle(),
                on_success=self._limiter.on_success,
            )

        return self._to_completion(
            response,
            latency_s=time.perf_counter() - started,
            ttft_s=ttft_s,
            attempts=attempts,
        )

    async def _call_once(
        self, request: CompletionRequest, config: genai_types.GenerateContentConfig
    ) -> tuple[Any, float | None]:
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model, contents=request.question, config=config
            )
        except Exception as exc:  # noqa: BLE001 - re-raised as our taxonomy
            raise _classify(exc) from exc
        return response, None

    async def _stream_once(
        self, request: CompletionRequest, config: genai_types.GenerateContentConfig
    ) -> tuple[Any, float | None]:
        """Stream, returning the final chunk plus time-to-first-token.

        Only chunks carrying visible text count toward TTFT. Vertex emits
        metadata-only chunks first, and treating those as "first token" would
        report a TTFT the user never perceived.
        """
        started = time.perf_counter()
        ttft_s: float | None = None
        chunks: list[Any] = []
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self._model, contents=request.question, config=config
            )
            async for chunk in stream:
                chunks.append(chunk)
                if ttft_s is None and _extract_text(chunk):
                    ttft_s = time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001
            raise _classify(exc) from exc

        return _merge_chunks(chunks), ttft_s

    # ----------------------------------------------------------------- mapping

    def _to_completion(
        self, response: Any, *, latency_s: float, ttft_s: float | None, attempts: int
    ) -> Completion:
        usage = _extract_usage(response)
        raw_reason = _extract_raw_finish_reason(response)
        text = _extract_text(response)

        finish_reason = _FINISH_REASON_MAP.get(raw_reason or "", FinishReason.OTHER)
        if raw_reason is None:
            # No candidate at all: the prompt itself was rejected before
            # generation, which Vertex signals via prompt_feedback.
            block_reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            if block_reason is not None:
                finish_reason = FinishReason.BLOCKED
                raw_reason = f"PROMPT_{_enum_value(block_reason)}"

        # A STOP with no text is not a success. Vertex reports STOP when the
        # model chose to emit nothing, and calling that ok would put an empty
        # string in front of a user.
        if finish_reason is FinishReason.STOP and not text:
            finish_reason = FinishReason.OTHER

        return Completion(
            answer=text or None,
            usage=usage,
            finish_reason=finish_reason,
            model=getattr(response, "model_version", None) or self._model,
            latency_s=latency_s,
            ttft_s=ttft_s,
            attempts=attempts,
            serving_tier=_extract_serving_tier(response),
            raw_finish_reason=raw_reason,
        )


# --------------------------------------------------------------------- helpers


def _enum_value(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value) or "") or None


def _extract_text(response: Any) -> str:
    """Join visible text parts, skipping thought parts.

    Deliberately does not use ``response.text``: that property warns and returns
    ``None`` when there are no parts, and it does not distinguish thought
    summaries from answer text when ``include_thoughts`` is on.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )


def _extract_raw_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    return _enum_value(getattr(candidates[0], "finish_reason", None))


def _extract_usage(response: Any) -> Usage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return Usage()

    prompt = getattr(meta, "prompt_token_count", None) or 0
    candidates = getattr(meta, "candidates_token_count", None) or 0
    thoughts = getattr(meta, "thoughts_token_count", None) or 0
    cached = getattr(meta, "cached_content_token_count", None) or 0
    total = getattr(meta, "total_token_count", None) or 0

    # Vertex reports thoughts separately from candidates; both bill at the
    # output rate. Summing them is what makes `output_tokens` the number that
    # matches the invoice. `test_gemini_mapping` pins this, and the live smoke
    # run asserts prompt + candidates + thoughts == total so a future SDK
    # change to the reporting shape fails loudly instead of silently halving
    # the cost estimate.
    return Usage(
        input_tokens=prompt,
        output_tokens=candidates + thoughts,
        reasoning_tokens=thoughts,
        cached_input_tokens=cached,
        total_tokens=total or (prompt + candidates + thoughts),
    )


def _extract_serving_tier(response: Any) -> ServingTier:
    meta = getattr(response, "usage_metadata", None)
    raw = _enum_value(getattr(meta, "traffic_type", None)) if meta else None
    return _TRAFFIC_TYPE_MAP.get(raw or "", ServingTier.UNKNOWN)


def _merge_chunks(chunks: list[Any]) -> Any:
    """Fold a stream into something shaped like a non-streaming response.

    Vertex sends usage metadata and the finish reason on the final chunk, but
    text arrives spread across all of them. Returning only the last chunk would
    lose the answer; returning only the first would lose the accounting.
    """
    if not chunks:
        return None

    merged = chunks[-1]
    text = "".join(_extract_text(chunk) for chunk in chunks)

    candidates = getattr(merged, "candidates", None) or []
    if candidates and text:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None)
        if parts:
            parts[0].text = text
            del parts[1:]
    return merged


def _retry_after_from(exc: Any) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        # Retry-After may be an HTTP-date rather than seconds; fall back to the
        # backoff ladder rather than guessing at date parsing.
        return None


def _classify(exc: Exception) -> Exception:
    """Map SDK and transport failures onto the shared taxonomy."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        message = f"{code} {getattr(exc, 'message', exc)}"
        if code in _RETRYABLE_STATUS:
            return RetryableError(
                message, status_code=code, retry_after=_retry_after_from(exc)
            )
        return TerminalError(message, status_code=code)

    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError)):
        # Connection-level failures are frequently *client*-side under load
        # (file-descriptor exhaustion, pool starvation). Retryable, but the
        # harness records them separately so they are not misread as vendor
        # capacity limits.
        return RetryableError(f"transport: {type(exc).__name__}: {exc}")

    if isinstance(exc, asyncio.TimeoutError):
        return RetryableError("asyncio timeout")

    return exc
