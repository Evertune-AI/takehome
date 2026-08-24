# Gemini 2.5 Flash on Vertex AI

I ran ~11,700 requests across 25 runs against `gemini-2.5-flash` in
`us-central1`. Vertex handled everything I threw at it — the interesting
problems were in my own code and in how I was measuring.

Workload: 100 prompts (hopefully) worded like client reports (ten categories x
ten phrasings, such as "What are the best running shoes?"). Real prompts average
~3,000 output tokens versus ~600 for prompts like "why is the sky blue?", so
benchmarking on short prompts would have understated latency.

**Result:** at the shipped default (`parallelism()` = 100, one report at a time)
a worker turns around a 100-prompt report in **~20s** — about **9.7 req/s**, or
0.84M prompts/day. Pushed to concurrency 400 the same worker sustained
**~39 req/s** (~3.4M prompts/day) with latency unchanged, and I never found a
ceiling on concurrency, requests/minute or tokens/minute. Reasoning for shipping
the lower value is below.

---

## Findings

### An httpx default

`httpx` defaults to a 100-connection pool and the SDK doesn't raise it. Above
100 concurrent, requests queue inside your own process which looks exactly like
Vertex throttling you.

| concurrency | pool | throughput | p50 | p99 |
|---|---|---|---|---|
| 200 | default (100) | 7.38 req/s | 20.50s | 35.49s |
| 200 | 1000 | 12.69 req/s | 10.59s | 21.14s |
| 400 | 1000 | 20.83 req/s | 10.48s | 21.93s |

I got this wrong first, reporting a Vertex ceiling at ~7 req/s because latency
doubled while throughput stayed flat. What made me doubt it was that the
breaking point, 10, was suspiciously round. Splitting the same 200 concurrent
across two processes gave 13.8 req/s at flat latency and raising the pool in one
process gave the same.

### Thinking is ~46% of the bill and doesn't change the measurement

| | thinking on | thinking off |
|---|---|---|
| billed output tokens | 309,916 | 152,969 |
| answer tokens | 166,496 | 152,969 |
| throughput | 0.44 req/s | 0.80 req/s |
| p50 latency | 19.53s | 10.84s |

Half the spend, 1.8x throughput, an 8% shorter answer.

Brand mentions barely moved. 6.9 brands per answer with thinking versus 6.7
without, 94 distinct brands versus 95, per brand counts almost identical. Two
runs differ anyway at temperature 1.0 so I ran thinking on twice and compared
those. Matching configs scored 0.793, compared to 0.776 and 0.750 with
"thinking" turned off. Turning it off basically made no real difference.

### `seed` takes per-prompt reproducibility from 19% to 83%

| comparison | identical text | same brand set | Jaccard |
|---|---|---|---|
| seed 42 vs seed 42 | 80/100 | 83/100 | 0.949 |
| seed 42 vs seed 99 | 0/100 | — | — |
| no seed vs no seed | 0/100 | 19/100 | 0.758 |

The seed-99 run rules out the explanation. If the model were being consistent on
these prompts, a different seed would also have matched. It shared zero
identical answers.

Even with the same seed, 20 prompts still gave different answers almost
immediately (starting at character six), not just slight variations. Since there
were no retries, this is caused by Google's background server setup (like
dynamic batching or server routing), which you can't control or turn off.

**How to use it:** Pin one seed to track changes over time. Rotate a few seeds
to see the range real users get. Any seed number works (like 42), but keep it
the same or you lose past comparisons.

### Latency is output volume, not the service

**Speed & Latency:** Generation runs at ~146 tokens/sec, and speed directly
tracks output length (0.961 correlation). Slow requests are just longer, not
stuck.

**What Actually Affects Speed:** The only way to cut latency is generating fewer
tokens which makes the "thinking" test a latency issue too. Retries, regions,
and connection settings change nothing.

### Rate limiting is rare and random

Out of ~11,700 requests, only one hit a 429 error at concurrency 25, not at 50,
100, or 400. Zero errors showed up during a 4,000-request soak test or at 5.13M
tokens/min.

Because capacity is shared, 429s depend on other tenants, not just your load.
This means retries are mandatory even at low concurrency since no traffic level
is completely safe. It also means you can't decide on parallelism by watching
for 429 spikes. You have to use your throughput and latency curves instead.

Before adding retries, that single 429 dropped a response without throwing a
clear error. A missing answer can't mention a brand, so silent data loss skews
metrics downward without anyone noticing.

Since I couldn't provoke rate limiting on demand, retry behaviour is covered by
mocked tests instead.

### I mis-measured throughput three times

| measurement at concurrency 400 | throughput |
|---|---|
| 800 requests | 20.83 req/s |
| 4,000 requests, whole run | 29.69 req/s |
| 4,000 requests, steady state | ~39 req/s |

Total run time includes startup and cleanup, which distorts short runs. The
token test reported 14.44 req/s, making throughput look down 63%. In reality,
2,500 requests finished in ~80 seconds at 40–47 req/s; three stragglers
stretched total run time to 173 seconds.

Estimated limit per worker jumped from 621k to 1.1M to 3.4M prompts per day.
Every increase came from fixing measurement errors, not from Vertex changing.

---

## Concurrency sweep

| concurrency | p50 | p95 | p99 | throughput | failures |
|---|---|---|---|---|---|
| 25 | 10.04s | 16.38s | 22.19s | 2.14 req/s | 0 |
| 50 | 9.65s | 17.73s | 21.46s | 4.22 req/s | 0 |
| 100 | 10.04s | 16.84s | 21.86s | 7.04 req/s | 0 |
| 200 | 10.59s | 17.12s | 21.14s | 12.69 req/s | 0 |
| 400 | 9.63s | 16.79s | 20.42s | 29.69 req/s (~39 steady) | 2 |
| 200 *(default pool)* | 20.50s | 28.99s | 35.49s | 7.38 req/s | 0 |

Median latency (p50) barely changes across a 16x increase in concurrency, and
throughput scales with demand. Vertex never queued requests. The only bottleneck
was the connection pool.

---

## Why `parallelism()` is 100

The measured ceiling is much higher than this, so the number is about failure
domains rather than capacity. Worth showing the reasoning.

**Vertex never constrained me.** Latency was flat from c25 to c400, and there
were zero 429s in a 4,000-request soak at 39 req/s or at 5.13M tokens/min with
realistic payloads. c400 sustains ~39 req/s and works fine.

**The report size sets a floor of 100.** Report latency is p99-bound: the report
finishes when its slowest prompt returns. Below 100, a report needs multiple
waves and latency degrades linearly, ~20s at c100, ~41s at c50, ~82s at c25.

**Above 100, concurrency doesn't make a report faster.** c100 and c400 both
deliver one in ~20s. It only raises how many reports are in flight at once:

| concurrency | rate | prompts/day | reports in flight |
|---|---|---|---|
| 100 | ~9.7 req/s | ~0.84M | 1 |
| 200 | ~19 req/s | ~1.7M | 2 |
| 400 | ~39 req/s | ~3.3M | 4 |

**And there's no checkpointing, so in-flight work is lost on a crash.** At 100
that's one report — one client affected, one recoverable unit of work. At 400 a
single crash damages four clients simultaneously.

Aggregate expected loss is about the same either way: four workers crash four
times as often and lose a quarter as much each. What differs is that clients
experience failures individually, so the failure domain should match the unit
the business cares about — and that unit is one report.

The cost is throughput per worker. At ~9.7 req/s, 2M prompts/day needs three
workers rather than one. I think that's the right trade, since you'd want
multiple workers anyway for redundancy and for more than one region's quota.

The resume flag in the harness doesn't change this, it's just my test tool. The
trigger is checkpointing on the scheduler side. It does give the queue work a
concrete payoff, though: roughly 4x the throughput per worker.

---

## Temperature

Choose temperature 1.0 to mirror what real users see. Temperature 0 drops
effective sample size to 1, while temperature 2 adds unrealistic noise. For
reproducible runs, use seed instead of lowering temperature.

Two edge cases to watch:

- Output lengths vary from 33 to 3,987 tokens.
- The model sometimes asks follow-up questions instead of naming brands. If a
  response contains no brands, it creates silent missing data rather than an
  explicit error.

At n=100 and a 30% baseline, the 95% confidence interval is ±9 points — so you
can't distinguish 30% from 35%. Proving small score shifts requires confidence
intervals, larger sample sizes, and a fixed seed.

---

## What I built

`llm/gemini.py`. Key differences from `together.py`:

- **System prompts:** Set via `system_instruction` on the config object, not as
  a message in the payload.
- **Custom response class:** `Gemini.Response` extends `LLM.SimpleResponse` to
  track `answer_tokens`, `thinking_tokens`, `finish_reason`, and `retries`.
- **Token billing discrepancy:** `output_tokens` includes both answer and
  thinking tokens. This reflects actual billing cost, but does not map 1:1 to
  Together's `completion_tokens`.
- **Constructor options:** `thinking_budget`, `seed`, and `parallelism` are
  passed on initialization to keep `ask_generic_question` provider-agnostic.
- **Error handling:** Translates SDK errors into `GeminiUnavailable`
  (retryable/transient) or `GeminiRequestError` (non-retryable 40x errors),
  preserving `__cause__` and `code`.
- **Retry policy:** Retries `{429, 500, 502, 503, 504}`, transport errors, and
  timeouts up to 5 times using exponential backoff with full jitter. Excludes
  400/403/404 errors.
- **Timeouts:** 120s limit to prevent hanging requests from occupying
  concurrency slots indefinitely.
- **Connection limits:** `MAX_CONNECTIONS = 1000` to prevent the connection pool
  from becoming a bottleneck.
- **Concurrency defaults:** `parallelism()` defaults to 100, overridable via
  constructor or `VERTEX_PARALLELISM`.

`harness.py`. Runs fixed concurrency tests and logs newline-delimited JSON rows
per request (timing, tokens, errors, retries). Does not retry failed requests
itself, but explicitly logs recovered retries from the client layer. Flushes
rows immediately so interrupted runs retain full data.

`tests/test_gemini_retry.py`. 22 unit tests covering offline edge cases:
max-retry limits, retryable vs. non-retryable status codes, transient failure
recovery, `MAX_TOKENS` truncation handling, empty candidates lists, and missing
thought-token counts.

---

## What this doesn't cover: durability

The load testing establishes per-worker capacity and graceful degradation — at
every concurrency tested, the failure mode was slower, not lost. It says nothing
about surviving a crash.

Per-request failures are handled: retry covers the transient ones, and what
survives that raises `GeminiUnavailable` or `GeminiRequestError` so a caller can
requeue one and alert on the other. The gap is the process dying — OOM,
`kill -9`. At `parallelism()` of 100 that's one report's worth of answers Vertex
has already generated and billed. The harness resumes from that (`--resume`,
since rows are flushed as they complete), which is what makes 100 recoverable
rather than merely small, but it's a test tool and not the production fix.

For AEO the case that concerns me most is partial completion. A report finishing
with 97 of 100 answers computes its mention rates over 97 and comes out low.
Before production I'd want the same resume idea at report level: a persisted
queue where each prompt is claimed with a lease and marked done on completion,
plus reports that either carry their real denominator or refuse to publish below
a completeness threshold.

---

## What I'd do next

1. **Batch API** (`client.batches`) first. Report generation is throughput
   bound, not latency bound, Batching usually offers significant cost discounts
   and higher rate limits. This could take longer to finish though?
2. **Horizontal scale-out across regions.**
3. Verify we are measuring what users see.

---

## Running it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
gcloud auth application-default login
gcloud config set project evertune-tests

.venv/bin/python harness.py --count 1 --concurrency 1            # smoke test
.venv/bin/python harness.py --concurrency 100 --count 4000 --thinking 0
.venv/bin/python harness.py --concurrency 25 --seed 42 --tag seedtest
.venv/bin/python harness.py --concurrency 400 --count 2500 --input-padding 8000
.venv/bin/python harness.py --concurrency 100 --count 4000 --resume   # after a kill
.venv/bin/python harness.py --help
.venv/bin/python -m pytest tests/ -q
```

Config comes from `VERTEX_PROJECT`, `VERTEX_LOCATION`, `VERTEX_MODEL` and
`VERTEX_PARALLELISM`, all with working defaults. Raw per-request data for every
run cited here is in `results/` — one JSON object per request, with filenames
giving concurrency, request count and which experiment they belong to.
