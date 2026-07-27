"""Vendor-neutral request/response types for the LLM layer.

The original `LLM.SimpleResponse` carried three fields: `answer`, `input_tokens`,
`output_tokens`. That shape cannot represent Gemini 2.5 Flash honestly:

  * Thinking tokens are billed at output rates but are reported in a separate
    field. Anything that reads only the visible-output counter under-reports the
    bill, silently.
  * A response can legitimately carry no text at all (safety block, or thinking
    exhausting the output budget). `answer: str` would hold `None` in those
    cases, and callers would `.strip()` a `NoneType`.
  * Under dynamic shared quota, which serving tier handled a request is not a
    constant. Vertex reports it per response, and it is worth keeping.

So `Usage` splits billable from informational counters, and `Completion` makes
the empty-answer case unrepresentable-by-accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class FinishReason(StrEnum):
    """Why generation stopped, collapsed to the cases callers act on.

    Vertex exposes 17 `FinishReason` values, most of which are image-modality
    or content-policy variants. Callers only branch four ways: I got my answer,
    I got a truncated answer, the model refused, or something else happened.
    Keeping the raw vendor value on `Completion.raw_finish_reason` means no
    information is lost for the write-up.
    """

    STOP = "stop"
    MAX_TOKENS = "max_tokens"
    BLOCKED = "blocked"
    OTHER = "other"


class ServingTier(StrEnum):
    """Which capacity pool served the request.

    Vertex reports this per response as `usage_metadata.traffic_type`. It is the
    difference between "we are on the shared pool and 429s are structural" and
    "we are on reserved capacity". Recording it turns an assumption in the load
    test into a measurement.
    """

    UNKNOWN = "unknown"
    ON_DEMAND = "on_demand"
    ON_DEMAND_PRIORITY = "on_demand_priority"
    ON_DEMAND_FLEX = "on_demand_flex"
    PROVISIONED = "provisioned"


@dataclass(frozen=True)
class Usage:
    """Token accounting.

    `output_tokens` is what you are *billed* for at the output rate: visible
    output plus reasoning. `reasoning_tokens` is a subset of it, broken out so
    the thinking cost is visible rather than merely included.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    total_tokens: int = 0

    @property
    def visible_output_tokens(self) -> int:
        """Output tokens the caller actually received as text."""
        return max(0, self.output_tokens - self.reasoning_tokens)

    def __add__(self, other: Usage) -> Usage:
        """Sum two usage records field by field, for run totals."""
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True)
class CompletionRequest:
    """A single generation request, vendor-neutral."""

    question: str
    system_prompt: str | None = None
    temperature: float = 0.0
    max_output_tokens: int | None = None

    reasoning_tokens: int | None = None
    """Reasoning/thinking budget. `None` = provider default, `0` = disabled.

    Vendor-neutral because reasoning budgets are no longer Gemini-specific, but
    the units (tokens) are the lowest common denominator. Providers that express
    this categorically map the integer onto their own scale.
    """

    stream: bool = False
    extra: dict = field(default_factory=dict)
    """Escape hatch for genuinely provider-specific knobs, so the shared type
    does not accumulate one field per vendor."""


@dataclass(frozen=True)
class Completion:
    """The result of a generation request.

    `answer` is deliberately `str | None`. A type checker will flag
    `completion.answer.strip()`, which is exactly the bug that makes blocked and
    truncated responses look like successes.
    """

    answer: str | None
    usage: Usage
    finish_reason: FinishReason
    model: str
    latency_s: float
    ttft_s: float | None = None
    attempts: int = 1
    serving_tier: ServingTier = ServingTier.UNKNOWN
    raw_finish_reason: str | None = None

    retry_status_codes: tuple[int | None, ...] = ()
    """Status code of each failed attempt that was retried.

    Carried per-completion rather than collected through ambient state, so a
    request's retry history cannot be confused with a concurrent request's.
    Separates 429 (throttling) from 5xx (backend faults) after the fact."""
    backoff_s: float = 0.0
    """Time spent asleep between attempts. The part of `latency_s` that is this
    client waiting, not the service responding."""
    admission_wait_s: float = 0.0
    """Time spent blocked on the concurrency limiter before the request was even
    issued. Also part of `latency_s` and also not the service's fault.

    Recorded because without it a limiter that is too tight is indistinguishable
    from a backend that is slow: both show up purely as latency. It is the only
    signal that can see client-side backpressure, since an open-loop arrival
    schedule is met by task creation whether or not the request can proceed."""

    @property
    def ok(self) -> bool:
        """True when the model produced a complete answer."""
        return self.finish_reason is FinishReason.STOP and bool(self.answer)

    @property
    def text(self) -> str:
        """The answer, or raise if there isn't one.

        For callers that would rather fail loudly than branch. Uses a local
        import to keep the type module free of dependencies on the error module.
        """
        if self.answer is None or not self.answer:
            from llm.errors import ContentBlockedError

            raise ContentBlockedError(
                f"no text in response (finish_reason={self.finish_reason.value}, "
                f"raw={self.raw_finish_reason})",
                finish_reason=self.finish_reason,
            )
        return self.answer
