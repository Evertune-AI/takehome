"""Prompt workloads.

Shaped after Evertune's actual problem domain — asking a model what it believes
about brands — rather than generic filler, because prompt shape drives both
thinking-token spend and safety-filter behavior, and a lorem-ipsum corpus would
mispredict both.

Everything is seeded and deterministic: two runs of the same workload issue
byte-identical prompts, so a latency difference between runs is a property of
the service and not of the inputs.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are a market research analyst. Answer concisely and factually. "
    "When asked to rank or list, return a plain numbered list with no preamble."
)

_CATEGORIES = [
    "running shoes",
    "noise-cancelling headphones",
    "electric vehicles",
    "meal kit delivery",
    "project management software",
    "credit cards",
    "mattresses",
    "home espresso machines",
    "password managers",
    "outdoor jackets",
    "electric toothbrushes",
    "meal replacement shakes",
    "robot vacuums",
    "travel backpacks",
    "smart thermostats",
]

_AUDIENCES = [
    "first-time buyers on a tight budget",
    "marathon runners",
    "remote software teams",
    "families with young children",
    "frequent business travelers",
    "college students",
    "retirees downsizing",
    "small business owners",
]

_ASKS = [
    "List the top 5 brands and give a one-line reason for each.",
    "Name the 3 strongest brands and the single biggest weakness of each.",
    "Rank the 5 most recommended brands from most to least recommended.",
    "Which 4 brands have the best reputation, and what drives it?",
]

# Padding for the large-input variants. Realistic filler: a research brief the
# model must read past to answer. Long *irrelevant* context is the honest test,
# because that is what production RAG payloads look like on a bad day.
_BRIEF_PARAGRAPH = (
    "Context from prior research: category penetration has been broadly flat "
    "year over year, with modest share shifts attributed to retail media spend "
    "rather than product differentiation. Survey respondents consistently "
    "over-index on price sensitivity when asked directly, but revealed "
    "preference data suggests brand familiarity dominates the final decision. "
    "Regional variation is meaningful but not decisive at the national level. "
)


@dataclass(frozen=True)
class Workload:
    """A named prompt corpus plus the request shape it is issued with."""

    name: str
    description: str
    system_prompt: str
    prompts: list[str]
    max_output_tokens: int | None
    approx_input_tokens: int
    approx_output_tokens: int
    """Used only for the pre-flight cost estimate. Actuals come from the run."""

    def cycle(self, seed: int = 0) -> Iterator[str]:
        """Endless deterministic stream of prompts, shuffled per pass.

        Cycling in a fixed order would let a long run correlate with prompt
        position; reshuffling each pass with a derived seed keeps it
        reproducible without that artifact.
        """
        rng = random.Random(seed)
        pass_no = 0
        while True:
            order = list(self.prompts)
            rng.shuffle(order)
            yield from order
            pass_no += 1


def _build_prompts(
    seed: int, count: int, padding_paragraphs: int, ask_suffix: str = ""
) -> list[str]:
    """Build `count` deterministic prompts with the given padding and suffix."""
    rng = random.Random(seed)
    prompts = []
    for _ in range(count):
        category = rng.choice(_CATEGORIES)
        audience = rng.choice(_AUDIENCES)
        ask = rng.choice(_ASKS)
        padding = _BRIEF_PARAGRAPH * padding_paragraphs
        prompts.append(f"{padding}Category: {category}. Audience: {audience}. {ask}{ask_suffix}")
    return prompts


SHORT = Workload(
    name="short",
    description="Compact brand-ranking questions; the default production shape.",
    system_prompt=SYSTEM_PROMPT,
    prompts=_build_prompts(seed=1, count=64, padding_paragraphs=0),
    max_output_tokens=512,
    approx_input_tokens=60,
    approx_output_tokens=200,
)

LONG_INPUT = Workload(
    name="long_input",
    description="Same questions behind ~2k tokens of irrelevant research brief.",
    system_prompt=SYSTEM_PROMPT,
    prompts=_build_prompts(seed=2, count=32, padding_paragraphs=24),
    max_output_tokens=512,
    approx_input_tokens=2200,
    approx_output_tokens=200,
)

LONG_OUTPUT = Workload(
    name="long_output",
    description="Short prompts that demand long answers; stresses output rate.",
    system_prompt=SYSTEM_PROMPT,
    prompts=_build_prompts(
        seed=3,
        count=32,
        padding_paragraphs=0,
        ask_suffix=" Then write a detailed 400-word analysis of the competitive dynamics.",
    ),
    max_output_tokens=2048,
    approx_input_tokens=70,
    approx_output_tokens=900,
)

TIGHT_BUDGET = Workload(
    name="tight_budget",
    description=(
        "Short prompts with a deliberately small output cap. Designed to catch "
        "the MAX_TOKENS-during-thinking failure: with thinking enabled the "
        "budget can be consumed before any visible text exists, yielding a "
        "200 OK with no answer."
    ),
    system_prompt=SYSTEM_PROMPT,
    prompts=_build_prompts(seed=4, count=32, padding_paragraphs=0),
    max_output_tokens=64,
    approx_input_tokens=60,
    approx_output_tokens=64,
)

ROOMY = Workload(
    name="roomy",
    description=(
        "The `short` questions with a deliberately generous output cap. Exists "
        "because `max_output_tokens` is a combined budget for thinking *and* "
        "visible output: measuring the cost of thinking against a 512-token cap "
        "measures the collision between the two parameters, not thinking itself. "
        "At 4096 the cap is far above any budget under test, so the thinking "
        "latency and cost curves are isolated."
    ),
    system_prompt=SYSTEM_PROMPT,
    prompts=_build_prompts(seed=1, count=64, padding_paragraphs=0),
    max_output_tokens=4096,
    approx_input_tokens=60,
    approx_output_tokens=200,
)

WORKLOADS: dict[str, Workload] = {
    w.name: w for w in (SHORT, LONG_INPUT, LONG_OUTPUT, TIGHT_BUDGET, ROOMY)
}
