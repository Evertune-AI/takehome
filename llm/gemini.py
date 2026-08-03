"""Gemini 2.5 Flash on Vertex AI.

Implements two interfaces deliberately. :meth:`Gemini.generate` returns the
full :class:`~llm.result.GenerationResult` the pipeline codes against.
:meth:`Gemini.ask_generic_question` satisfies the existing :class:`~llm.llm.LLM`
contract, and is a lossy projection of the same call -- lossy in ways that are
documented on the method rather than hidden, because ``SimpleResponse`` cannot
represent either a split token count or an HTTP 200 that is not an answer.

The provider-specific handling here is driven by three things about this model
that do not fit the shape of a generic chat completion:

1. **Reasoning tokens are billed as output but excluded from the visible output
   count.** They are summed for billing and kept separate for analysis.
2. **Reasoning and the output cap share one allowance**, so a request whose
   thinking consumes the budget returns HTTP 200, ``STOP``, and empty text.
   :class:`RequestProfile` sizes ``max_output_tokens`` to include the thinking
   budget for exactly this reason.
3. **Capacity is not metered per project.** There is no per-project quota on
   this model (DESIGN.md 2.2), so the limits configured here are ours: a spend
   and blast-radius control, not a mirror of a vendor allowance.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Sequence

from google import genai
from google.genai import types

from .dispositions import (
    Disposition,
    classify_response,
    disposition_for_fault,
    visible_text,
)
from .faults import ProviderFault, classify_exception
from .llm import LLM
from .result import GenerationResult, TokenUsage
from .retry import RetryPolicy
from .transport import (
    TransportConfig,
    assert_transport_pinned,
    build_http_options,
)

DEFAULT_MODEL = "gemini-2.5-flash"

#: Refresh a token this far before it expires, so no request races the expiry.
_CREDENTIAL_SKEW_S = 300.0


@dataclass(frozen=True, slots=True)
class RequestProfile:
    """Per-profile request shaping.

    Exists because a single set of generation parameters cannot serve both a
    600-token brand ranking and a 4,000-token report: the output cap, the
    thinking budget and the clipping floor all differ, and getting the cap
    wrong is what produces silent truncation.
    """

    name: str = "default"
    projected_output_tokens: int = 600
    thinking_budget: int | None = 1024
    output_margin_tokens: int = 256
    min_expected_chars: int = 1
    temperature: float = 0.0

    @property
    def max_output_tokens(self) -> int:
        """Output cap sized to hold reasoning *and* the answer.

        This is the mitigation for DESIGN.md 6.2. Reasoning tokens are drawn
        from the same allowance as visible output, so a cap set to the expected
        answer length alone leaves nothing for the answer once the model has
        finished thinking -- and the resulting empty response arrives as a
        successful-looking 200. Truncation rates approaching 100% are
        achievable on a profile capped this way.
        """
        return (
            self.projected_output_tokens
            + max(0, self.thinking_budget or 0)
            + self.output_margin_tokens
        )


#: Reasoning on, matching production. Benchmarks taken with it off do not
#: describe production behaviour: it moves latency and cost by roughly an
#: order of magnitude.
BRAND_RANKING = RequestProfile(
    name="brand_ranking",
    projected_output_tokens=600,
    thinking_budget=1024,
    min_expected_chars=32,
)

#: Reasoning off. For establishing a floor, never for capacity planning.
NO_THINKING_BASELINE = RequestProfile(
    name="no_thinking_baseline",
    projected_output_tokens=600,
    thinking_budget=0,
    min_expected_chars=32,
)


class Gemini(LLM):
    """Vertex AI adapter for Gemini 2.5 Flash."""

    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        max_concurrent: int = 100,
        max_keepalive: int | None = None,
        timeout_s: float | None = 600.0,
        profile: RequestProfile = BRAND_RANKING,
        retry_policy: RetryPolicy | None = None,
        safety_settings: Sequence[types.SafetySetting] | None = None,
        safety_settings_id: str = "vertex-default",
        credentials: Any = None,
        client: Any = None,
        verify_transport: bool = True,
    ) -> None:
        self._model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self._profile = profile
        self._retry = retry_policy or RetryPolicy()
        self._safety_settings = list(safety_settings) if safety_settings else None
        self.safety_settings_id = safety_settings_id

        self.transport = TransportConfig(
            max_concurrent=max_concurrent,
            max_keepalive=max_keepalive,
            timeout_s=timeout_s,
        )

        self._credentials = credentials
        self._refresh_lock = asyncio.Lock()

        if client is not None:
            self._client = client
        else:
            self._client = genai.Client(
                vertexai=True,
                project=project or os.getenv("GOOGLE_CLOUD_PROJECT"),
                location=location or os.getenv("GOOGLE_CLOUD_LOCATION"),
                credentials=credentials,
                http_options=build_http_options(self.transport),
            )

        if verify_transport:
            # Fail at construction rather than discovering from a capacity
            # number that quietly measured our own connection pool.
            assert_transport_pinned(self._client, self.transport)

    # -- LLM contract ----------------------------------------------------

    def parallelism(self) -> int:
        """Concurrency bound, for the legacy :class:`LLM` interface.

        Reported from the transport config rather than a constant, so this can
        never drift from the pool that actually enforces it. It remains the
        wrong *unit* -- capacity varies with output length, so one request
        count cannot be right for both a short ranking and a long report --
        and the pipeline uses a token budget instead. See DESIGN.md 5.2.
        """
        return self.transport.max_concurrent

    async def ask_generic_question(
        self,
        system_prompt: str,
        question: str,
        temperature: float,
    ) -> LLM.SimpleResponse:
        """Answer a question, projected onto ``SimpleResponse``.

        Lossy in two ways that callers needing either property should avoid by
        using :meth:`generate` instead:

        * ``output_tokens`` reports **billed** output, reasoning included.
          There is no correct single value -- the vendor bills the sum but only
          the visible portion corresponds to ``answer`` -- and understating
          spend is the worse of the two errors.
        * A non-answer raises rather than returning. ``answer: str`` cannot
          represent a refusal, a recitation block, or a truncation, so the
          alternative would be handing empty text to the caller as though the
          request had succeeded.
        """
        result = await self.generate(
            question,
            system_prompt=system_prompt,
            profile=replace(self._profile, temperature=temperature),
        )
        if not result.ok:
            raise ProviderFault(
                f"request resolved as {result.disposition.value}: "
                f"{result.fault_detail or 'no detail'}",
                http_status=result.http_status,
                detail=result.fault_detail,
            )
        return LLM.SimpleResponse(
            answer=result.answer or "",
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.billed_output_tokens,
        )

    # -- rich interface --------------------------------------------------

    async def generate(
        self,
        question: str,
        *,
        system_prompt: str | None = None,
        profile: RequestProfile | None = None,
    ) -> GenerationResult:
        """Issue one request and classify however it resolves.

        Never raises for a request-level outcome: a throttle, a refusal and a
        clipped answer all come back as results carrying their disposition, so
        the caller records every one of them. Recording only successes leaves
        no way to answer why the failures failed.
        """
        profile = profile or self._profile
        config = self._build_config(system_prompt, profile)
        started = perf_counter()
        # Written by each attempt so the final one's duration survives a
        # failure; separated from total elapsed, which includes backoff.
        timing = {"upstream_ms": 0.0}

        async def attempt() -> Any:
            await self._ensure_credentials()
            call_started = perf_counter()
            try:
                return await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=question,
                    config=config,
                )
            finally:
                timing["upstream_ms"] = (perf_counter() - call_started) * 1000.0

        try:
            outcome = await self._retry.run(attempt)
        except ProviderFault as fault:
            return self._result_for_fault(fault, timing, started, profile)
        except Exception as exc:  # defensive: classification is total
            return self._result_for_fault(
                classify_exception(exc), timing, started, profile
            )

        decode_started = perf_counter()
        response = outcome.value
        disposition, detail = classify_response(
            response, min_expected_chars=profile.min_expected_chars
        )
        usage = TokenUsage.from_usage_metadata(
            getattr(response, "usage_metadata", None)
        )
        text = visible_text(response)
        decode_ms = (perf_counter() - decode_started) * 1000.0

        return GenerationResult(
            disposition=disposition,
            answer=text if disposition is Disposition.COMPLETE else (text or None),
            finish_reason=_finish_reason_of(response),
            block_reason=_block_reason_of(response),
            fault_type=None,
            fault_detail=detail,
            http_status=200,
            model=self._model,
            model_version=getattr(response, "model_version", None),
            traffic_type=_traffic_type_of(response),
            usage=usage,
            attempts=outcome.attempts,
            upstream_ms=timing["upstream_ms"],
            decode_ms=decode_ms,
            elapsed_ms=(perf_counter() - started) * 1000.0,
        )

    async def close(self) -> None:
        closer = getattr(self._client, "aio", None)
        close = getattr(closer, "close", None) or getattr(self._client, "close", None)
        if close is None:
            return
        result = close()
        if asyncio.iscoroutine(result):
            await result

    # -- internals -------------------------------------------------------

    def _build_config(
        self, system_prompt: str | None, profile: RequestProfile
    ) -> types.GenerateContentConfig:
        thinking = None
        if profile.thinking_budget is not None:
            # Pinned explicitly: left unset, the model chooses its own budget
            # and two runs are no longer comparable.
            thinking = types.ThinkingConfig(thinking_budget=profile.thinking_budget)
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=profile.temperature,
            max_output_tokens=profile.max_output_tokens,
            thinking_config=thinking,
            safety_settings=self._safety_settings,
        )

    def _result_for_fault(
        self,
        fault: ProviderFault,
        timing: dict[str, float],
        started: float,
        profile: RequestProfile,
    ) -> GenerationResult:
        return GenerationResult(
            disposition=disposition_for_fault(fault),
            answer=None,
            fault_type=fault.fault_type,
            fault_detail=fault.message,
            http_status=fault.http_status,
            model=self._model,
            attempts=self._retry.max_attempts if fault.retryable else 1,
            upstream_ms=timing["upstream_ms"],
            elapsed_ms=(perf_counter() - started) * 1000.0,
        )

    async def _ensure_credentials(self) -> None:
        """Refresh credentials off the event loop, at most once concurrently.

        ``Credentials.refresh`` is a blocking network call. Left on the loop it
        stalls every in-flight request for the duration of a token exchange,
        which presents as an unexplained periodic latency spike rather than as
        anything obviously auth-related. The double-check inside the lock stops
        a burst of expiring requests from queueing one refresh each.
        """
        credentials = self._credentials
        if credentials is None or not _needs_refresh(credentials):
            return
        async with self._refresh_lock:
            if not _needs_refresh(credentials):
                return
            from google.auth.transport.requests import Request

            await asyncio.to_thread(credentials.refresh, Request())


def _needs_refresh(credentials: Any) -> bool:
    if not getattr(credentials, "valid", False):
        return True
    expiry = getattr(credentials, "expiry", None)
    if expiry is None:
        return False
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return (expiry - now).total_seconds() <= _CREDENTIAL_SKEW_S


def _finish_reason_of(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    return None if reason is None else getattr(reason, "name", str(reason))


def _block_reason_of(response: Any) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    reason = getattr(feedback, "block_reason", None)
    return None if reason is None else getattr(reason, "name", str(reason))


def _traffic_type_of(response: Any) -> str | None:
    usage = getattr(response, "usage_metadata", None)
    traffic = getattr(usage, "traffic_type", None)
    return None if traffic is None else getattr(traffic, "name", str(traffic))


__all__ = ["BRAND_RANKING", "NO_THINKING_BASELINE", "Gemini", "RequestProfile"]
