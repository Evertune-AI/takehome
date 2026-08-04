"""Generate the 30,000-request soak workload.

Every level of the concurrency sweep issued barely more requests than its
concurrency, so the top ones absorbed a single burst and then drained --
concurrency 6,000 issued 6,500 requests and spent 15% of its run at
saturation. That measures burst absorption, not a sustained rate, and it is
the largest caveat on every number the sweep produced.

This is the same level with enough work behind it to hold the queue full:
30,000 requests at concurrency 6,000 is roughly five rounds rather than one,
so in-flight should sit at the ceiling for most of the run instead of decaying
from the first second.

It reuses ``make_sweep.build`` unchanged, so the workload is identical to
sweep level 6,000 in every respect except the request count -- same corpus,
same profile, same unlimited budget, same retries-off. A difference between
this run and that one is attributable to duration.

Two things it should settle:

* **Whether the sawtooth survives a full queue.** Throughput at 6,000 swung
  between near zero and 160 req/s with loop lag peaking every ten seconds or
  so. If that is burst-and-drain it should flatten here; if it persists over
  five rounds it is something structural.
* **What only shows up over time** -- pool churn, memory creep, and whether
  Vertex's 0.07% refusal rate holds when the draw is sustained rather than
  momentary.

Persistence is on: answer text is written as well as performance records. The
A/B found writing to be 0.00% of request-seconds at every level, but that was
measured over seconds, and this is the run long enough to challenge it.

    python scripts/make_soak.py            # write the file
    python scripts/make_soak.py --plan     # just show what it would be
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_sweep import BILLED_OUTPUT_PER_REQUEST, ROOT, build, load_corpus

OUT_DIR = ROOT / "workloads" / "soak"

#: Concurrency 6,000 is the top of the sweep and the highest level actually
#: measured. Not higher: this host has 16,384 ephemeral ports, and with `h2`
#: absent httpx opens one connection per in-flight request, so the port range
#: -- not Vertex -- would be what gave way somewhere above ~16,000.
CONCURRENCY = 6_000

#: ~5 rounds through the queue, against 1.1 for the sweep level.
REQUESTS = 30_000

PRICE_PER_MTOK_OUTPUT = 2.50


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true", help="show, do not write")
    args = parser.parse_args(argv)

    corpus, defaults = load_corpus()
    document = build(
        CONCURRENCY, REQUESTS, corpus, defaults,
        group="soak", responses=True,
    )
    document["name"] = "sweep_30000"
    document["description"] = (
        f"Soak at concurrency {CONCURRENCY:,} with {REQUESTS:,} requests, "
        f"answer text persisted. Identical to sweep level {CONCURRENCY:,} "
        f"except for the request count, so the queue stays full for roughly "
        f"five rounds instead of draining after one."
    )

    path = OUT_DIR / f"{document['name']}.json"
    if not args.plan:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    tokens = REQUESTS * BILLED_OUTPUT_PER_REQUEST
    print(f"{document['name']}  ->  {path.relative_to(ROOT)}")
    print(f"  {CONCURRENCY:,} concurrent, {REQUESTS:,} requests, "
          f"{REQUESTS / CONCURRENCY:.1f} rounds through the queue")
    print(f"  responses persisted, resume on")
    print(f"  ~{tokens:,} billed output tokens, "
          f"~${tokens / 1e6 * PRICE_PER_MTOK_OUTPUT:.2f} at list rates "
          f"(estimate only -- the dry run computes it properly)")
    print("\nDry-runs first; nothing is issued without --confirm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
