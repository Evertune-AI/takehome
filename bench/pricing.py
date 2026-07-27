"""Cost model.

Every rate here is an **estimate** and is the single place they live, so no
number in the write-up is hand-typed. Verify against the live pricing page
before quoting these to anyone who cares about the actual invoice.

The one non-obvious thing: thinking tokens bill at the *output* rate. That is
why `Usage.output_tokens` is defined as visible + reasoning — so cost is a
straight multiply and there is no opportunity to forget the reasoning term.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm.types import Usage

PRICING_SOURCE = "https://cloud.google.com/vertex-ai/generative-ai/pricing"
PRICING_CHECKED = "2026-07-26"


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token rates for one model."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float = 0.0

    def cost(self, usage: Usage) -> float:
        """Dollar cost of one usage record at these rates."""
        billed_input = max(0, usage.input_tokens - usage.cached_input_tokens)
        return (
            billed_input * self.input_per_mtok
            + usage.cached_input_tokens * self.cached_input_per_mtok
            + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000


PRICING: dict[str, ModelPricing] = {
    # Reasoning tokens are billed at output rate; see module docstring.
    "gemini-2.5-flash": ModelPricing(
        input_per_mtok=0.15, output_per_mtok=1.25, cached_input_per_mtok=0.0375
    ),
    "gemini-2.5-flash-lite": ModelPricing(
        input_per_mtok=0.10, output_per_mtok=0.40, cached_input_per_mtok=0.025
    ),
}

_FALLBACK = PRICING["gemini-2.5-flash"]


def pricing_for(model: str) -> ModelPricing:
    """Best-effort lookup.

    Vertex returns versioned model strings (``gemini-2.5-flash-001``) even when
    you request an alias, so match on prefix rather than equality.
    """
    if model in PRICING:
        return PRICING[model]
    for name, price in sorted(PRICING.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(name):
            return price
    return _FALLBACK


def cost_of(model: str, usage: Usage) -> float:
    """Dollar cost of `usage` for `model`."""
    return pricing_for(model).cost(usage)


def estimate_cost(model: str, n_requests: int, input_tokens: int, output_tokens: int) -> float:
    """Pre-flight estimate, used to gate spend before a run starts."""
    return pricing_for(model).cost(
        Usage(
            input_tokens=input_tokens * n_requests,
            output_tokens=output_tokens * n_requests,
        )
    )
