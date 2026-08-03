"""The rich result type the pipeline codes against.

This is the per-request half of the record schema in DESIGN.md 7. The pipeline
fields -- ``batch_id``, ``lane_id``, ``item_id``, ``enqueued_at`` and the queue
timings -- are added by the engine in Phase 1, because the provider has no idea
it is part of a batch.

Two schema decisions are load-bearing and worth restating here, where the code
that implements them lives:

* **Token counts are kept split three ways.** Only the sum is billable, only
  the visible portion is analysable, and the vendor reports them separately.
  Collapsing them into one ``output_tokens`` -- as ``LLM.SimpleResponse`` must
  -- either understates spend or reports a figure that cannot be reconciled
  with the text beside it.
* **There is no ``cost_usd``.** Cost is derived at analysis time from token
  counts against a versioned price table. Freezing it at write time makes a
  wrong rate card unfixable without reissuing every request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .dispositions import Disposition


@dataclass(slots=True)
class TokenUsage:
    """Token accounting for one request.

    ``billed_output`` is ``visible_output + hidden_output``. The vendor bills
    reasoning at the output rate while excluding it from the visible output
    count, so the naive reading of "output tokens" understates spend by
    whatever share reasoning took.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    visible_output_tokens: int = 0
    hidden_output_tokens: int = 0

    @property
    def billed_output_tokens(self) -> int:
        return self.visible_output_tokens + self.hidden_output_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.billed_output_tokens

    @classmethod
    def from_usage_metadata(cls, usage: Any) -> "TokenUsage":
        """Read the SDK's ``usage_metadata``, tolerating absent fields.

        Every count is optional in the response and several are ``None`` on
        error paths, so each is coerced rather than assumed.
        """

        def count(name: str) -> int:
            value = getattr(usage, name, None) if usage is not None else None
            return int(value) if isinstance(value, (int, float)) else 0

        return cls(
            input_tokens=count("prompt_token_count"),
            cached_input_tokens=count("cached_content_token_count"),
            visible_output_tokens=count("candidates_token_count"),
            hidden_output_tokens=count("thoughts_token_count"),
        )


@dataclass(slots=True)
class GenerationResult:
    """One request's outcome, whether or not it produced an answer."""

    disposition: Disposition
    answer: str | None = None

    finish_reason: str | None = None
    block_reason: str | None = None

    fault_type: str | None = None
    fault_detail: str | None = None
    http_status: int | None = None

    model: str | None = None
    model_version: str | None = None
    traffic_type: str | None = None

    usage: TokenUsage = field(default_factory=TokenUsage)

    attempts: int = 1
    upstream_ms: float = 0.0
    decode_ms: float = 0.0
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        """True only for a genuinely usable answer.

        Note this is *not* "no exception was raised" -- the whole point of the
        disposition taxonomy is that those two differ.
        """
        return self.disposition is Disposition.COMPLETE

    def as_record(self) -> dict[str, Any]:
        """Flatten to the JSONL shape in DESIGN.md 7.

        Emitted for failed requests too, with whatever partial data survived.
        A run where only successes are recorded cannot answer any question
        about why the failures failed.
        """
        return {
            "disposition": self.disposition.value,
            "finish_reason": self.finish_reason,
            "block_reason": self.block_reason,
            "fault_type": self.fault_type,
            "fault_detail": self.fault_detail,
            "http_status": self.http_status,
            "model": self.model,
            "model_version": self.model_version,
            "traffic_type": self.traffic_type,
            "answer": self.answer,
            "input_tokens": self.usage.input_tokens,
            "cached_input_tokens": self.usage.cached_input_tokens,
            "visible_output_tokens": self.usage.visible_output_tokens,
            "hidden_output_tokens": self.usage.hidden_output_tokens,
            "billed_output_tokens": self.usage.billed_output_tokens,
            "attempts": self.attempts,
            "upstream_ms": round(self.upstream_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


__all__ = ["GenerationResult", "TokenUsage"]
