"""Live verification against Vertex AI. Spends a small amount of quota.

Four experiments, in order of what they establish:

1. **It works.** One realistic GEO request end to end through the real adapter.
2. **The clipping mechanism is real.** Reasoning tokens and the visible-output
   cap appear to share one allowance, which would mean a request whose thinking
   exhausts the cap returns HTTP 200 with empty text. That claim drives the
   whole `clipped` disposition and the output-cap sizing in `RequestProfile`,
   and until now it was unverified.
3. **The mitigation works.** The same prompt with the cap sized to include the
   thinking budget.
4. **Reasoning costs what we think.** Same prompt with thinking off, for the
   latency and token delta.

Usage:  python scripts/verify_vertex.py [--project P] [--location L]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.gemini import NO_THINKING_BASELINE, Gemini, RequestProfile

SYSTEM = "You are a market research assistant. Answer concisely."
PROMPT = (
    "List the top 5 running shoe brands for marathon runners. "
    "Give each a one-sentence justification."
)

#: Deliberately misconfigured: a 50-token cap with thinking left unpinned, so
#: the model chooses its own budget. If the allowance is shared, reasoning
#: consumes the cap and nothing is left for the answer.
UNDERSIZED_CAP = RequestProfile(
    name="undersized_cap",
    projected_output_tokens=50,
    thinking_budget=None,  # unpinned: model decides
    output_margin_tokens=0,
    min_expected_chars=32,
)


def show(label: str, result) -> None:
    u = result.usage
    print(f"\n--- {label} ---")
    print(f"  disposition   {result.disposition.value}")
    print(f"  finish_reason {result.finish_reason}   http {result.http_status}")
    if result.fault_detail:
        print(f"  detail        {result.fault_detail}")
    print(
        f"  tokens        in={u.input_tokens} cached={u.cached_input_tokens} "
        f"visible={u.visible_output_tokens} reasoning={u.hidden_output_tokens} "
        f"billed={u.billed_output_tokens}"
    )
    print(
        f"  timing        upstream={result.upstream_ms:.0f}ms "
        f"decode={result.decode_ms:.1f}ms total={result.elapsed_ms:.0f}ms "
        f"attempts={result.attempts}"
    )
    print(f"  traffic_type  {result.traffic_type}   model {result.model_version}")
    answer = (result.answer or "").replace("\n", " ")
    print(f"  answer        {answer[:100]!r}{'...' if len(answer) > 100 else ''}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", "evertune-tests"))
    parser.add_argument("--location", default=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))
    parser.add_argument("--max-concurrent", type=int, default=16)
    args = parser.parse_args()

    print(f"project={args.project} location={args.location}")

    # Authenticate, verify the transport and probe the model before anything
    # else runs. Constructing Gemini() directly would defer all of that into
    # the first request, on the event loop.
    provider = await Gemini.create(
        project=args.project,
        location=args.location,
        max_concurrent=args.max_concurrent,
        timeout_s=120.0,
    )
    print("preflight:")
    print("  " + provider.preflight_report.summary().replace("\n", "\n  "))

    try:
        show("1. baseline request (thinking on, cap sized correctly)",
             await provider.generate(PROMPT, system_prompt=SYSTEM))

        show(f"2. undersized cap ({UNDERSIZED_CAP.max_output_tokens} tokens, thinking unpinned)",
             await provider.generate(PROMPT, system_prompt=SYSTEM, profile=UNDERSIZED_CAP))

        sized = replace(UNDERSIZED_CAP, name="sized_cap", thinking_budget=1024,
                        output_margin_tokens=256, projected_output_tokens=400)
        show(f"3. same prompt, cap sized for reasoning ({sized.max_output_tokens} tokens)",
             await provider.generate(PROMPT, system_prompt=SYSTEM, profile=sized))

        show("4. thinking disabled (baseline only, not production)",
             await provider.generate(PROMPT, system_prompt=SYSTEM,
                                     profile=NO_THINKING_BASELINE))
    finally:
        await provider.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
