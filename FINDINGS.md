# Gemini 2.5 Flash on Vertex AI — integration and load findings

**15,826 live requests across 38 runs, $2.30 of spend, us-central1.** Every number
below is regenerated from the JSONL in [`bench/results/`](bench/results/) by
`python -m bench.analyze` — none are transcribed by hand.

```bash
python -m bench.analyze bench/results/*.jsonl --charts bench/results
```

---

## Executive summary

1. **The service is fast and, in this window, effectively unthrottled.** With a
   warm connection pool, p99 is flat at ~2.4s from concurrency 1 to 64 while
   goodput scales linearly to **3,074 successful answers/min**. Three 429s
   total, across 15,826 requests.
2. **Thinking is the entire performance story.** Latency is 98% explained by
   reasoning-token count at **~6.4s per 1,000 thinking tokens**. Turning
   thinking off is 8× faster, 7× more throughput, and 11× cheaper per usable
   answer. It is on by default.
3. **`thinking_budget` and `max_output_tokens` share one allowance.** Setting the
   budget at or above the cap silently destroys 98% of responses — HTTP 200,
   fully billed, no answer.
4. **Streaming cannot hide thinking latency.** TTFT collapses to full response
   time when thinking is on (2.56s of a 2.58s response).
5. **My adaptive concurrency limiter was worse than a fixed cap** — 56% less
   goodput — and the data explains why.

The single highest-value configuration change is `thinking_budget=0`. Everything
else is second-order.

---

## 1. Behaviour under load

### Concurrency sweep (warm pool, ≥100 samples per level)

![concurrency sweep](bench/results/sweep_warm.png)

| Concurrency | Goodput | p50 | p95 | p99 | 429s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 54/min | 0.92s | 1.96s | 6.71s¹ | 0 |
| 2 | 125/min | 0.98s | 1.57s | 2.14s | 0 |
| 4 | 248/min | 0.93s | 1.58s | 2.21s | 0 |
| 8 | 363/min | 0.96s | 1.79s | 2.41s | 0 |
| 16 | 865/min | 0.92s | 1.86s | 2.31s | 0 |
| 32 | 1,522/min | 1.04s | 1.93s | 2.53s | 0 |
| 64 | **3,074/min** | 1.08s | 2.05s | 2.42s | 0 |

¹ a single request of 100.

Goodput scales linearly across a 64× concurrency range with **no latency
penalty and no throttling**. I never found the knee. Whatever the ceiling is, it
is above 3,000 rpm from one client, and the binding constraint at c=64 was still
my own concurrency setting rather than anything Vertex did.

### Sustained load

10,301 requests over 10 minutes at concurrency 16 — **zero errors, zero 429s,
zero drift**:

| Minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p50 | 0.88 | 0.87 | 0.87 | 0.85 | 0.85 | 0.88 | 0.91 | 0.88 | 0.90 | 0.90 |
| p99 | 2.15 | 2.14 | 2.14 | 2.13 | 2.13 | 2.18 | 2.25 | 2.23 | 2.23 | 2.26 |

Not one of the 10,301 requests exceeded 5s. First-minute p50 0.88s, last-minute
0.90s. If dynamic shared quota is going to bite, it did not bite here.

### These numbers are server-bound, and here is the proof

![client health](bench/results/client_health.png)

A load test can only claim to have found the *service's* limit if it can rule
out having found the *client's*. Those look identical from outside — throughput
plateaus, latency climbs, connections fail — and confusing them produces a
confident, wrong capacity number. Throughout the soak:

- **Event-loop lag**: p50 1.2ms, max 19ms. The asyncio loop was never
  saturated, so measured latency is not padded with client scheduling delay.
- **File descriptors**: peak 27 against a soft limit of 1,048,576. Nowhere near
  exhaustion. (This is a real trap on default macOS/Linux limits, where a few
  hundred concurrent requests can hit `RLIMIT_NOFILE` and produce connection
  errors that read as backend refusal.)

### Coordinated omission: looked for, not found

Closed-loop load testing — N workers each issuing the next request as soon as
the last returns — lets the service dictate the offered load. If the backend
slows, the client automatically sends less, so throughput *always* appears to
scale and the backpressure hides in the tail. I built an open-loop driver
(Poisson arrivals at a fixed rate, independent of service state) to detect this.

| Rate | Requests | p50 | p99 | **Arrival queue delay p99** |
| ---: | ---: | ---: | ---: | ---: |
| 1 rps | 50 | 0.93s | 2.23s | 0.02s |
| 2 rps | 98 | 0.93s | 2.29s | 0.00s |
| 4 rps | 226 | 0.95s | 2.30s | 0.00s |
| 8 rps | 463 | 0.91s | 2.21s | 0.00s |

**Queue delay is zero at every rate** — the client never fell behind the arrival
schedule, so no latency percentile here is measured against a schedule that
slipped. Open- and closed-loop agree at p99 ≈ 2.2s.

This is a negative result and I am reporting it as one. The instrumentation's
value is that it licenses trust in every other number in this document, not that
it caught anything.

---

## 2. What I learned about this model

### Thinking is the whole ballgame

![thinking isolated](bench/results/thinking_isolated.png)

Identical workload, identical concurrency, output cap 4096 so it cannot
interfere:

| `thinking_budget` | p50 | Goodput | Reasoning share of output | Cost / answer |
| --- | ---: | ---: | ---: | ---: |
| **0** | **0.86s** | **454/min** | 0% | **$0.00012** |
| 512 | 3.62s | 121/min | 74.8% | $0.00066 |
| 2048 | 7.60s | 57/min | 89.3% | $0.00149 |
| −1 (dynamic) | 6.89s | 64/min | 88.7% | $0.00129 |

![latency vs reasoning tokens](bench/results/reasoning_latency.png)

Within the dynamic-thinking run, **latency correlates with reasoning tokens at
r=0.98, slope ~6.4s per 1,000 thinking tokens**. This is not a load effect —
concurrency was fixed at 8 and there were no retries. It is simply how long the
model spends thinking.

That relationship is worth internalising, because it explains a class of
mystery: a reasoning model produces a **bimodal, heavy-tailed latency
distribution even at concurrency 1**, and it will look like backend instability
to anyone who is not recording thinking tokens. Two easy mistakes compound it:
not setting `thinking_config` at all (dynamic thinking is the default), and
reading `candidates_token_count` without `thoughts_token_count` — which hides
both the latency driver *and* most of the bill.

Three surprises:

- **"Dynamic" is not frugal.** `thinking_budget=-1` spent 88.7% of output tokens
  on reasoning, statistically indistinguishable from a hard 2048 budget. It does
  not appear to mean "spend what the question warrants"; it means "spend
  freely". It is also the default.
- **Thinking is billed at the output rate** but reported in a separate counter.
  Verified live: `prompt + candidates + thoughts == total`. They are disjoint,
  so billable output is the *sum* — `tests/test_live_smoke.py` asserts this
  against the real API so a future SDK change fails loudly instead of quietly
  halving every cost estimate.
- **Thinking quality did not visibly improve the answers** on this workload
  (brand ranking). I did not run a rigorous quality eval — see limitations — but
  at 11× the cost per answer, the burden of proof is on thinking.

### `thinking_budget` and `max_output_tokens` are not independent

![thinking vs cap collision](bench/results/thinking.png)

My first ablation ran budgets 0→2048 against `max_output_tokens=512`:

| `thinking_budget` | Total output | Visible | Reasoning | Truncated | Cost / usable answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 90 | 90 | 0 | 0/60 | $0.00012 |
| 512 | 505 | 101 | 390 | 30/60 | $0.00122 |
| 2048 | 508 | **20** | 488 | **59/60** | **$0.03850** |
| −1 | 508 | **20** | 488 | 56/60 | $0.00952 |

Total output clamps at ~508 in every case. **Thinking is drawn from the
`max_output_tokens` allowance**, so a budget at or above the cap starves the
answer: at 2048 against a 512 cap, thinking took 488 tokens and left 20,
truncating 98% of responses. You get HTTP 200, you are billed for all 508
tokens, and you get nothing usable — **321× the cost per usable answer**.

Nothing in the API signals this. The two parameters read as orthogonal, and the
default (`-1`) behaves like a budget larger than any cap you are likely to set.

**Rule: `max_output_tokens` must exceed `thinking_budget` plus your longest
expected answer.** This was a bug in my own experiment before it was a finding.

### Failure modes that return HTTP 200

Three distinct ways to get a successful-looking response with no usable content:

| Cause | `finish_reason` | Has text? | Billed? |
| --- | --- | --- | --- |
| Thinking consumed the output budget | `MAX_TOKENS` | No | Yes |
| Answer genuinely longer than the cap | `MAX_TOKENS` | Partial | Yes |
| Safety / recitation / blocklist / SPII | `SAFETY` etc. | No | Partly |
| Prompt rejected before generation | *(no candidate)* | No | — |

A caller checking `status_code == 200` counts all of these as successes. This
is why `Completion.answer` is typed `str | None` with an enum finish reason
rather than `str`: a type checker rejects `completion.answer.strip()`, so the
mistake cannot be made silently.

Truncation is not only a thinking problem — the `tight_budget` workload
truncated **70% of responses at a 64-token cap with thinking fully disabled**.
Undersized output caps break answers on their own.

### Streaming cannot hide thinking latency

| Config | TTFT p50 | Total p50 | Benefit |
| --- | ---: | ---: | ---: |
| thinking off | **0.31s** | 1.01s | 69% faster to first token |
| thinking dynamic | 2.56s | 2.58s | **1%** |

With thinking on, TTFT *is* the response time: the model reasons silently before
emitting a single visible token, so there is nothing to stream until it is
essentially done. The standard "stream it so it feels responsive" mitigation
does not apply to a reasoning model. With thinking off, streaming is a large,
cheap UX win.

### Input tokens are nearly free; output tokens are everything

| Workload | Input | Output | p50 | Cost / answer |
| --- | ---: | ---: | ---: | ---: |
| short | ~60 | ~90 | 1.05s | $0.00013 |
| long_input | **~2,200** | ~90 | **1.06s** | $0.00034 |
| long_output | ~70 | ~900 | **5.67s** | $0.00089 |

A 37× increase in input tokens moved p50 by 0.01s. Prefill is effectively free
in latency terms; only the bill moves (2.6×). Generous RAG context is cheap
latency-wise — a useful thing to know before optimising the wrong end.

### Operational details worth knowing

- **`vertexai=True` is now legacy.** In `google-genai` 2.14.0 the parameter is
  documented as "Legacy flag for `enterprise`" — Vertex AI is being rebranded to
  Gemini Enterprise Agent Platform. Both work today. This code uses
  `enterprise=True`.
- **`usage_metadata.traffic_type`** reports the serving tier per request:
  `ON_DEMAND | ON_DEMAND_PRIORITY | ON_DEMAND_FLEX | PROVISIONED_THROUGHPUT`.
  All 15,826 of my requests came back `ON_DEMAND`, which *confirms* rather than
  assumes that this was dynamic shared quota. It is also how you would verify
  provisioned throughput is actually being used after you buy it.
- **The SDK's retry facility is off by default, and dangerous to half-enable.**
  `retry_options=None` means `stop_after_attempt(1)`. But a bare
  `HttpRetryOptions()` — easy to pass while setting timeouts — silently enables
  **5 attempts across 408/429/5xx**. That would absorb throttling below your
  instrumentation and make a load test report a near-zero error rate while the
  backend sheds load. This integration disables it explicitly and retries in
  `llm/retry.py`, where attempts are counted.
- **`ThinkingConfig.thinking_level`** (`MINIMAL|LOW|MEDIUM|HIGH`) now exists
  alongside `thinking_budget`. Untested here; worth evaluating as a more
  portable expression of intent than a raw token count.
- **Vertex serves a pinned version** (`gemini-2.5-flash-002`) when you request
  the alias. `Completion.model` records what actually served, since aliases move
  under you.
- **IAM**: `roles/aiplatform.user` alone is not enough for
  `gcloud auth application-default set-quota-project`, which needs
  `serviceusage.services.use`. Harmless here because calls name the project
  explicitly, but it will bite a service account.

---

## 3. Decisions and tradeoffs

### Reshaping the interface

The original `LLM` returned `SimpleResponse(answer: str, input_tokens,
output_tokens)`. Three things made that untenable for this model, and each maps
to a finding above: thinking tokens have nowhere to go, `answer: str` cannot
represent a blocked response, and a constant `parallelism()` is the wrong shape
against a quota pool that has no fixed size.

`ask_generic_question()` is kept as a shim over `complete()` — the refactor
should be legible as a migration and must not silently break an existing caller.

**Content blocks return rather than raise.** The plan called for a
`ContentBlockedError`, and I changed my mind while implementing: a safety block
is a legitimate model outcome, not a transport failure, and raising pushes
callers toward a `try/except` that treats "the model declined" identically to
"the network failed." It also makes blocked responses invisible to a load
harness that has to count them. The exception survives on the opt-in strict
accessor `Completion.text` and on the legacy shim, whose return type promises a
`str`.

### The adaptive limiter lost

![limiter](bench/results/limiter.png)

Same offered load, 300 requests, ceiling 64:

| | Start | End | Goodput | p95 | 429s |
| --- | ---: | ---: | ---: | ---: | ---: |
| static | 64 | 64 | **2,508/min** | **2.21s** | 0 |
| AIMD | 16 | 29 | 1,107/min | 14.67s | 0 |

**56% less goodput and a 6.6× worse p95, for no benefit.** The trajectory shows
why: it started at 16, probed up to only 29 across the whole run, and never met
a single 429 to justify the caution. Most of that 14.7s p95 is *my own admission
queue* — latency is timed from before slot acquisition, so client-side queueing
is included, which is the honest end-to-end number but means the tail was
self-inflicted.

The design error is identifiable, not just the outcome. My AIMD is
**pessimistic** — start low, probe up, back off on congestion. That is right for
TCP, where a sender genuinely cannot know path capacity. It is wrong here, where
the failure mode is an occasional throttling episode against a baseline of
abundant capacity: you pay the ramp cost continuously to insure against
something rare. The fix is an **optimistic** limiter — start at the ceiling, cut
hard on the first 429, recover additively. Same control law, inverted initial
condition. I did not run it, because with zero 429s all session it would only
have tied the static limiter; it needs a genuinely throttled window to mean
anything.

**Recommendation: ship the static limiter.** `AdaptiveLimiter` stays in the tree
because the interface is the point — `parallelism()` delegating to a strategy is
what makes the swap a config change — but the default should be what measured
better.

### Reporting two error rates, not one

A single "error rate" is not well defined, and reporting one is how two honest
measurements of the same endpoint disagree by an order of magnitude:

- **Offered-attempt error rate** — failed attempts / all attempts. What the
  service did. Retries counted, because they happened.
- **Delivered failure rate** — requests with no usable answer / all requests.
  What the caller experienced, after retries did their job.

A backend can show 30% on the first and 0% on the second simultaneously. The
first is your headroom; the second is your SLO. `bench/analyze.py` always emits
both, and `test_analyze.py` pins the case where they diverge.

---

## 4. What I got wrong

Recording this because the reasoning is more useful than a clean narrative.

**Three hypotheses proposed, three rejected.** My first sweep showed a fat tail —
2.4% of requests over 5s, p99 6–11s. I proposed in turn that it was (a)
server-side variance, (b) cold-start, and (c) closed-loop load shape. Each died:
the slow requests sat at median 27–59% of each run, not at the start; and the
soak is closed-loop, the highest-volume run in the dataset, with the *best* tail
in it (0 of 10,301 over 5s).

Re-running the sweep with one warm shared pool and ≥100 samples per level
collapsed p99 from 7–11s to a flat ~2.4s and raised c=64 goodput 37%. That is
consistent with connection establishment being the cause — but the re-run also
happened later in the session, so **pool warmth and time-of-session are
confounded and I cannot fully separate them.** The operational conclusion is the
same either way: build one client and keep it. The scientific question is open.

**My cost gate has a real defect.** The soak estimated 1,200 requests and issued
10,301 — the service was 8.6× faster than the planner assumed — so it cost $1.27
against a $0.31 estimate. Duration-bounded runs cannot be priced from guessed
throughput. The gate should require a hard request cap, or estimate from
measured throughput after a pilot. Total session spend was $2.30 against ~$1.60
planned, entirely from this.

**My first thinking ablation measured the wrong thing.** Sweeping the budget to
2048 against a 512-token cap measured the two parameters colliding, not the cost
of thinking. It produced a genuine finding by accident, but the
latency-vs-reasoning regressions from that run (r=0.02, r=−0.49 on n=4) were
computed on degenerate samples pinned at the ceiling and are meaningless. They
are excluded. The corrected run at cap 4096 gives r=0.98.

---

## 5. Limitations

- **One region, one project, one afternoon.** Dynamic shared quota allocates
  from a global pool against real-time demand from every other tenant. My
  finding of near-zero throttling is a statement about this window, not a
  property of the service. **A DSQ throughput number without a timestamp is not
  meaningful.**
- **Throughput was measured; quality was not.** Everything here counts tokens
  and seconds. Whether thinking improves answers on Evertune's actual task is
  the question that decides whether `thinking_budget=0` is right, and it needs a
  quality eval this exercise does not contain.
- **One client, one machine.** No test of multiple concurrent clients sharing a
  project's quota, which is the realistic production shape.
- **Together is unverified.** No API key was available. It is migrated onto the
  new interface and covered by mocked tests, but has not been run against the
  live API. One behavioural change: the original sent the user turn before the
  system turn, which these models are not trained for; corrected and pinned by a
  test rather than changed silently.
- **The 429 path is barely exercised.** Three 429s in 15,826 requests means the
  retry logic is tested by unit tests, not by production conditions.

---

## 6. What I would do before production

**Before shipping**

1. **Set `thinking_budget=0` explicitly** and validate answer quality against it.
   This is worth 8× latency, 7× throughput, and 11× cost. If quality requires
   thinking, budget it explicitly and raise `max_output_tokens` well above it.
2. **Assert `max_output_tokens > thinking_budget + expected answer length`** at
   construction time. This misconfiguration is silent, expensive, and destroys
   most of your responses.
3. **Alert on `finish_reason`, not status codes.** Truncation and safety blocks
   are HTTP 200. Track blocked and empty rates as first-class SLIs.
4. **Ship the static limiter**; keep the adaptive one behind a flag until a
   genuinely throttled window can validate the optimistic variant.
5. **One long-lived client per process.** Worth 37% throughput and the entire
   latency tail in my data.

**Before trusting it at scale**

6. **Provisioned Throughput.** My results say nothing about a bad day, and DSQ
   offers no guarantee by construction. `traffic_type` gives a free way to
   verify reserved capacity is actually serving you. Also evaluate
   `ON_DEMAND_PRIORITY` / `ON_DEMAND_FLEX`, which appear in the enum and suggest
   tiers between the two.
7. **Multi-region failover.** DSQ is allocated regionally; us-central1 being
   healthy today is not a plan.
8. **Batch Prediction API** for batch-shaped traffic, at roughly half the online
   price.
9. **Re-run the sweep in a throttled window** — off-hours, or at genuinely high
   concurrency — to characterise the 429 path with real data rather than unit
   tests.
10. **Model lifecycle.** Google is retiring 2.5-family variants and shipping
    newer generations. Pin the served version, monitor `Completion.model` for
    drift, and treat the alias as a moving target.

**What I would most want to know**

- Does thinking actually improve answers on Evertune's task? Everything about
  the cost/latency recommendation hinges on it, and I could not answer it here.
- What does a genuinely throttled window look like? I never saw one, so the
  retry and admission-control design is unvalidated against the conditions it
  exists for.
- What is the real ceiling? Goodput was still linear at 3,074 rpm with the
  client's own limiter binding. I never found the knee.
