# Evertune Take-home Exercise: Adding Gemini 2.5 Flash

This repo contains a small sample of our LLM vendor integration. We'd like you to add support for Gemini 2.5 Flash on Google Vertex and report back on your findings.

# Setup

You'll need the `gcloud` CLI installed and configured against our project, which we will provide for you.

# What to build

Implement Gemini 2.5 Flash as a provider in this system, and demonstrably prove it will hold up at production scale. We care about both halves of that sentence: a working integration *and* the evidence that it will not fall over when we point real traffic at it.

How you structure the code is up to you — the existing providers are a reference, not a template. If something about Gemini doesn't fit those patterns, deviate and tell us why.

For the "prove it works at scale" half: design and run whatever load tests, harnesses, or experiments you'd want to see before signing off on this for production. Show us the numbers, the failure modes you uncovered, and the headroom (or lack thereof) you found.

# Deliverables

We're less interested in a "completed checklist" and more interested in what you learned. In your write-up, we'd like to see:

- How the integration behaves under realistic load. Pick a workload, run it, and tell us what you observed.
- Anything you discovered about this model — quirks, failure modes, parameters that mattered, things that surprised you compared to other LLMs you've used.
- Decisions you made and the tradeoffs behind them. If you tried something that didn't work, that's worth including too.
- What you'd want to do next if this were going to production, and what you'd want to know before getting there.

---

# Submission

**The write-up is [FINDINGS.md](FINDINGS.md).** Everything below is how to run it.

## Setup

Developed on **Python 3.14.6**. Verified on **3.11, 3.12, 3.13 and 3.14** — CI
runs the full suite on all four, and `bench.analyze` produces byte-identical
output across them, so the committed run data reproduces regardless of
interpreter.

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

gcloud auth login
gcloud config set project <project-id>
gcloud auth application-default login
gcloud auth application-default set-quota-project <project-id>

cp .env.example .env   # then export GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION
```

## Layout

| Path | What it is |
| --- | --- |
| `llm/types.py` | `Usage`, `Completion`, `CompletionRequest` — vendor-neutral |
| `llm/errors.py` | Retryable / terminal / content-blocked taxonomy |
| `llm/retry.py` | Backoff policy and per-attempt retry telemetry |
| `llm/concurrency.py` | `StaticLimiter` and the AIMD `AdaptiveLimiter` |
| `llm/gemini.py` | Gemini 2.5 Flash on Vertex |
| `llm/together.py` | Existing provider, migrated (mocked tests only — no key available) |
| `bench/` | Load harness: workloads, drivers, client probe, analysis, charts |
| `bench/results/` | `runs.zip` (all 38 runs, 15,826 requests) plus charts. Every number in the write-up comes from here. |

## Tests

```bash
./venv/bin/python -m pytest -q
```

Live tests hit the real API and cost money, so they are opt-in:

```bash
RUN_LIVE_TESTS=1 ./venv/bin/python -m pytest -m live -q
```

## Load tests

Every experiment is a dry run by default: it prints the plan and an estimated
cost and sends nothing. `--confirm` is what spends money.

```bash
./venv/bin/python -m bench.run --experiment sweep
./venv/bin/python -m bench.run --experiment sweep --confirm
```

Experiments: `smoke`, `sweep`, `openloop`, `thinking`, `soak`, `payload`,
`streaming`, `limiter`.

## Regenerating the write-up's numbers

```bash
./venv/bin/python -m bench.analyze bench/results --charts bench/results
```

Runs are stored as a single `bench/results/runs.zip` and read straight out of
it — 15,826 per-request records in 539KB, versus 10MB loose. A fresh run writes
a loose `.jsonl`; fold it in with:

```bash
./venv/bin/python -m bench.archive pack bench/results
```
