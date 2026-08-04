"""Gemini 2.5 Flash on Vertex AI.

Implements two interfaces deliberately. :meth:`Gemini.generate` returns the
full :class:`~llm.result.GenerationResult` the pipeline codes against.
:meth:`Gemini.ask_generic_question` satisfies the existing :class:`~llm.base.LLM`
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

from ..base import LLM
from ..dispositions import Disposition, disposition_for_fault
from ..faults import ProviderFault
from ..result import GenerationResult
from ..retry import RetryPolicy
from .auth import needs_refresh, refresh_credentials, resolve_credentials
from .classify import (
    block_reason_of,
    classify_response,
    finish_reason_of,
    traffic_type_of,
    usage_from_response,
    visible_text,
)
from .faults import classify_exception
from .transport import (
    TransportConfig,
    assert_transport_pinned,
    build_http_options,
    live_pool_limits,
    sdk_retry_attempts,
    verify_descriptor_headroom,
)

DEFAULT_MODEL = "gemini-2.5-flash"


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
    #: ``None`` or a negative value lets the model pick its own budget. Either
    #: way there is then no budget to derive output headroom from, which is
    #: what ``max_output_tokens_override`` exists for.
    thinking_budget: int | None = 1024
    output_margin_tokens: int = 256
    min_expected_chars: int = 1
    temperature: float = 0.0
    #: Sets the cap directly instead of deriving it. The only way to say
    #: "think as long as you like, and still leave room for an answer".
    #: Negative means **send no cap at all**, so the model's own maximum
    #: applies and nothing is truncated by our configuration.
    max_output_tokens_override: int | None = None

    @property
    def max_output_tokens(self) -> int | None:
        """Output cap sized to hold reasoning *and* the answer.

        This is the mitigation for DESIGN.md 6.2. Reasoning tokens are drawn
        from the same allowance as visible output, so a cap set to the expected
        answer length alone leaves nothing for the answer once the model has
        finished thinking -- and the resulting empty response arrives as a
        successful-looking 200. Truncation rates approaching 100% are
        achievable on a profile capped this way.

        The derivation has one blind spot, which is what the override is for.
        An unbounded thinking budget contributes zero headroom here while
        removing every limit on the other side, so the cap *shrinks* exactly as
        reasoning becomes free to grow. Verified live: a request in that shape
        came back ``MAX_TOKENS`` with 0 visible tokens and 47 reasoning tokens,
        and was billed for them. ``RunConfig.warnings`` flags the combination.
        """
        if self.max_output_tokens_override is not None:
            # Negative: omit the field entirely. Any MAX_TOKENS that then
            # comes back is the model's own limit rather than ours, which is
            # what a ceiling search wants -- our cap must not be one of the
            # ceilings under test.
            if self.max_output_tokens_override < 0:
                return None
            return self.max_output_tokens_override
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

#: The cheapest request that still proves the whole path works. Used by
#: preflight only -- reasoning off and a tiny cap, so it costs almost nothing.
_PROBE = RequestProfile(
    name="preflight_probe",
    projected_output_tokens=16,
    thinking_budget=0,
    output_margin_tokens=16,
    min_expected_chars=1,
)
_PROBE_PROMPT = "Reply with the single word: ready"


@dataclass(slots=True)
class PreflightReport:
    """What preflight established, and what each step cost.

    The timings matter as much as the pass/fail: ``credentials_ms`` is latency
    that would otherwise have been charged to the first request of the run and
    folded into a baseline measurement.
    """

    project: str | None
    location: str | None
    model: str
    credentials_ms: float = 0.0
    refresh_ms: float = 0.0
    probe_ms: float = 0.0
    probe_disposition: str | None = None
    pool_limits: tuple[int | None, int | None] = (None, None)
    sdk_retry_attempts: int | None = None
    descriptor_warning: str | None = None

    @property
    def total_ms(self) -> float:
        return self.credentials_ms + self.refresh_ms + self.probe_ms

    def summary(self) -> str:
        parts = [
            f"project={self.project} location={self.location} model={self.model}",
            f"pool={self.pool_limits} sdk_retry_attempts={self.sdk_retry_attempts}",
            f"credentials={self.credentials_ms:.0f}ms refresh={self.refresh_ms:.0f}ms "
            f"probe={self.probe_ms:.0f}ms ({self.probe_disposition or 'skipped'})",
        ]
        if self.descriptor_warning:
            parts.append(f"WARNING: {self.descriptor_warning}")
        return "\n".join(parts)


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
        #: Populated by :meth:`create`; ``None`` if constructed directly.
        self.preflight_report: PreflightReport | None = None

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

        #: Whether SDK internals can be inspected. False when a custom client
        #: is injected, which has no internals of ours to check.
        self._verify_transport = verify_transport
        if verify_transport:
            # Fail at construction rather than discovering from a capacity
            # number that quietly measured our own connection pool.
            assert_transport_pinned(self._client, self.transport)

    # -- startup ---------------------------------------------------------

    @classmethod
    async def create(cls, **kwargs: Any) -> "Gemini":
        """Build a provider that is authenticated and verified before it returns.

        **This is the entry point orchestration should use.** Constructing
        ``Gemini`` directly leaves credentials to be resolved lazily inside the
        first request, on the event loop -- which was observed live to cost 22
        seconds and then fail with a connection reset during the token
        exchange. Resolving up front means an environment problem surfaces
        before a batch is queued, and no request's latency secretly includes a
        token exchange.
        """
        credentials = kwargs.pop("credentials", None)
        probe = kwargs.pop("probe", True)
        if credentials is None:
            credentials, discovered_project = await resolve_credentials()
            kwargs.setdefault("project", discovered_project)

        provider = cls(credentials=credentials, **kwargs)
        provider.preflight_report = await provider.preflight(probe=probe)
        return provider

    async def preflight(self, *, probe: bool = True) -> PreflightReport:
        """Authenticate, verify the transport, and optionally probe the model.

        Safe to call more than once. Every step is one that would otherwise
        happen implicitly during the run, at a moment when it is both more
        expensive and harder to attribute.
        """
        api_client = getattr(self._client, "_api_client", None)
        report = PreflightReport(
            project=getattr(api_client, "project", None),
            location=getattr(api_client, "location", None),
            model=self._model,
        )

        if self._credentials is None:
            started = perf_counter()
            self._credentials, _ = await resolve_credentials()
            report.credentials_ms = (perf_counter() - started) * 1000.0

        if needs_refresh(self._credentials):
            started = perf_counter()
            await refresh_credentials(self._credentials)
            report.refresh_ms = (perf_counter() - started) * 1000.0

        if self._verify_transport:
            assert_transport_pinned(self._client, self.transport)
            report.pool_limits = live_pool_limits(self._client)
            report.sdk_retry_attempts = sdk_retry_attempts(self._client)
        report.descriptor_warning = verify_descriptor_headroom(self.transport)

        if probe:
            # One real round trip. Establishes the TLS connection, confirms the
            # model and region are reachable, and turns "the credentials parsed"
            # into "the credentials are accepted" -- which are not the same
            # claim, and only the second one is worth starting a run on.
            started = perf_counter()
            result = await self.generate(_PROBE_PROMPT, profile=_PROBE)
            report.probe_ms = (perf_counter() - started) * 1000.0
            report.probe_disposition = result.disposition.value
            if result.fault_type is not None:
                raise ProviderFault(
                    f"preflight probe failed: {result.fault_type}: "
                    f"{result.fault_detail}",
                    http_status=result.http_status,
                )

        return report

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
            outcome = await self._retry.run(attempt, classify=classify_exception)
        except ProviderFault as fault:
            return self._result_for_fault(fault, timing, started)
        except Exception as exc:  # defensive: classification is total
            return self._result_for_fault(classify_exception(exc), timing, started)

        decode_started = perf_counter()
        response = outcome.value
        disposition, detail = classify_response(
            response, min_expected_chars=profile.min_expected_chars
        )
        usage = usage_from_response(response)
        text = visible_text(response)
        decode_ms = (perf_counter() - decode_started) * 1000.0

        return GenerationResult(
            disposition=disposition,
            answer=text if disposition is Disposition.COMPLETE else (text or None),
            finish_reason=finish_reason_of(response),
            block_reason=block_reason_of(response),
            fault_type=None,
            fault_detail=detail,
            http_status=200,
            model=self._model,
            model_version=getattr(response, "model_version", None),
            traffic_type=traffic_type_of(response),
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
    ) -> GenerationResult:
        return GenerationResult(
            disposition=disposition_for_fault(fault),
            answer=None,
            fault_type=fault.fault_type,
            fault_detail=fault.message,
            http_status=fault.http_status,
            retry_after_s=fault.retry_after_s,
            model=self._model,
            attempts=self._retry.max_attempts if fault.retryable else 1,
            upstream_ms=timing["upstream_ms"],
            elapsed_ms=(perf_counter() - started) * 1000.0,
        )

    async def _ensure_credentials(self) -> None:
        """Renew an expiring token off the event loop, once per expiry.

        Mid-run top-up only: a long batch outlives its token. Preflight is what
        establishes credentials in the first place, so by the time this runs
        there is normally nothing to do and it costs one attribute read.

        ``Credentials.refresh`` is a blocking network call. Left on the loop it
        stalls every in-flight request for the duration of a token exchange,
        which presents as an unexplained periodic latency spike rather than as
        anything obviously auth-related. The double-check inside the lock stops
        a burst of simultaneously-expiring requests from queueing one exchange
        each.
        """
        if not needs_refresh(self._credentials):
            return
        async with self._refresh_lock:
            if not needs_refresh(self._credentials):
                return
            await refresh_credentials(self._credentials)


__all__ = [
    "BRAND_RANKING",
    "NO_THINKING_BASELINE",
    "Gemini",
    "PreflightReport",
    "RequestProfile",
]
