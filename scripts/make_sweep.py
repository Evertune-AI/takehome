"""Generate the concurrency sweep workloads.

One file per level, identical in every respect except concurrency, so a
difference between two runs is attributable to the one thing that changed.

Two deliberate choices, both about making ceilings *visible* rather than
survivable:

**The harness imposes no limit of its own.** The token budget is set absurdly
high and the burst allowance long, so admission control never paces anything.
Whatever stops a run is a real ceiling -- our sockets, our CPU, or Vertex --
and not a number I chose. `gated_by_budget` should read ~0% in every result;
if it does not, the sweep is measuring my own throttle and the level is void.

**Retries are off.** One attempt per request. Production would retry, but a
retry that succeeds turns a vendor refusal into a success with `attempts=2`,
and the throttle rate -- the thing a ceiling search is looking for -- is
understated. Off, a 429 stays a 429 and a connection reset stays a reset.

Requests come from the real GEO corpus, replayed with distinct ids. Replay
rather than generation: reasoning length depends on how hard the model finds a
question, so invented prompts of the right token count would still cost and
take the wrong amount.

Reasoning is disabled. That makes each request short and cheap -- ~187 billed
output tokens against ~867 with reasoning on -- which is the point: it puts
*concurrency* under test rather than token throughput. These runs therefore do
not describe production latency or cost, and are not meant to.

    python scripts/make_sweep.py            # write the files
    python scripts/make_sweep.py --plan     # just show what they would be
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "workloads" / "geo_sample.json"
OUT_DIR = ROOT / "workloads"

#: (concurrency, request count). Counts are roughly 3-5x concurrency with a
#: floor, so each level reaches steady state without paying for more of it
#: than is needed to see one.
LEVELS: list[tuple[int, int]] = [
    (1, 50),        # baseline: the latency floor everything else is measured against
    (10, 100),
    (25, 150),
    (50, 250),
    (100, 400),
    (250, 750),
    (500, 1000),
    (750, 1500),
    (1000, 2000),
    (2000, 3000),   # stretch: expected to break something, which is the point
]

#: Measured with reasoning disabled, for the cost estimate only. Most answers
#: come in near 196; comparison prompts run several times longer, so this is
#: deliberately above the observed mean.
BILLED_OUTPUT_PER_REQUEST = 300


def load_corpus() -> tuple[list[dict], dict]:
    doc = json.loads(CORPUS.read_text(encoding="utf-8"))
    return doc["requests"], doc.get("defaults", {})


def build(concurrency: int, count: int, corpus: list[dict], defaults: dict) -> dict:
    requests = []
    for index in range(count):
        source = dict(corpus[index % len(corpus)])
        # Replay keeps the prompt real; the id makes each request its own row
        # so resume and analysis can tell them apart.
        source["item_id"] = f"c{concurrency:04d}-{index:05d}"
        source["profile"] = "short"
        requests.append(source)

    return {
        "name": f"sweep_c{concurrency:04d}",
        "description": (
            f"Concurrency sweep, level {concurrency}. Real GEO prompts replayed, "
            f"reasoning disabled for short cheap requests, harness limits removed "
            f"and retries off so any ceiling reached is a real one."
        ),
        "config": {
            "workers": concurrency,
            "run_dir": "results",
            "resume": True,
            "provider": {
                "location": "us-central1",
                "model": "gemini-2.5-flash",
                # The pool must allow every in-flight request a socket, or it
                # becomes the ceiling and the run measures our client.
                "max_concurrent": concurrency,
                "max_keepalive": concurrency,
                "timeout_s": 120.0,
            },
            "regulator": {
                # Effectively unlimited: admission control must never be what
                # stops this run.
                "token_budget_per_min": 1_000_000_000,
                "max_concurrent": concurrency,
                "burst_seconds": 600.0,
            },
            "retry": {
                "max_attempts": 1,
                "deadline_s": 300.0,
                "base_delay_s": 0.5,
                "max_delay_s": 30.0,
            },
            "ledger": {
                # Answer text is over half the bytes and this sweep does not
                # read it; answer_chars still proves answers arrived.
                "observations": True,
                "responses": False,
                "queue_size": 16384,
                "batch_max": 256,
            },
            "profiles": {
                "short": {
                    "thinking_budget": 0,
                    # Sized from a smoke test, not from the mean. Most answers
                    # land at 144-206 tokens, but head-to-head comparison
                    # prompts run far longer -- a 428 cap clipped 10% of a
                    # 10-request sample, all of them that template. The run
                    # would then report ~90% completion at every level and read
                    # as Vertex refusing a tenth of the traffic, when the cap
                    # was mine. (Truncation also shortens generation, but
                    # measured here that was noise -- 3678ms clipped against
                    # 3657ms complete, because the answer only wanted 466
                    # tokens. It matters when the gap is wide: a 50-token cap
                    # against an answer wanting ~867 returned 9x faster.)
                    "projected_output_tokens": 800,
                    "output_margin_tokens": 256,
                    "min_expected_chars": 16,
                    "temperature": 0.0,
                }
            },
        },
        "defaults": {k: v for k, v in defaults.items() if k != "profile"},
        "requests": requests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true", help="show, do not write")
    args = parser.parse_args(argv)

    corpus, defaults = load_corpus()
    total_requests = sum(count for _, count in LEVELS)
    total_tokens = total_requests * BILLED_OUTPUT_PER_REQUEST

    print(f"{'level':>6}{'requests':>10}{'sockets':>10}   file")
    for concurrency, count in LEVELS:
        document = build(concurrency, count, corpus, defaults)
        path = OUT_DIR / f"{document['name']}.json"
        if not args.plan:
            path.write_text(
                json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(f"{concurrency:>6}{count:>10}{concurrency:>10}   {path.relative_to(ROOT)}")

    print(
        f"\n{len(LEVELS)} levels, {total_requests:,} requests, "
        f"~{total_tokens:,} billed output tokens, "
        f"~${total_tokens / 1e6 * 2.50:.2f} at list rates (unverified)"
    )
    print("Each level dry-runs first; nothing is issued without --confirm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
