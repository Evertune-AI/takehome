# Gemini 2.5 Flash on Vertex AI — integration and load findings

**15,826 recorded requests across 38 runs, ~$4.61 of spend, us-central1, in a
single 33-minute window.** (Plus ~144 connection warm-up requests, ≈$0.04, which
were issued and paid for but discarded rather than recorded — the harness now
counts them; these runs predate that fix, so the totals here are a marginal
underestimate.) Every number below is recomputed from the run data in
[`bench/results/runs.zip`](bench/results/):

```bash
python -m bench.analyze bench/results --charts bench/results
```

Some figures in this document (per-minute buckets, regressions across runs, the
client-health aggregates) are *derived from* that data by ad-hoc analysis rather
than printed directly by `bench.analyze`. Nothing is transcribed by hand, but
"run one command and get this document" would be an overstatement.

---

## Executive summary

1. **Sustained throughput is ~1,030 answers/min at concurrency 16**, measured
   over 10 minutes with zero errors and zero 429s. A 15-second burst at
   concurrency 64 reached 3,074/min; that number is real but unvalidated for
   duration, and I flag it as a burst rather than a capacity.
2. **Latency is a linear function of generated tokens — about 6.3s per 1,000
   output tokens (~159 tok/s) — and it does not matter whether those tokens are
   visible or "thinking".** Thinking is expensive because it generates tokens
   you never see, not because thinking is a distinct slow path.
3. **`thinking_budget` and `max_output_tokens` share one allowance.** A budget
   at or above the cap truncates 98% of responses to a ~20-token fragment,
   billed in full.
4. **Turning thinking off is 8.0× faster and 10.5× cheaper per answer** on this
   workload.
5. **My adaptive limiter lost to a fixed cap — but the experiment could not have
   shown anything else**, and I explain the arithmetic rather than claim the win.

The single highest-value change is `thinking_budget=0`. Everything else is
second-order.

---

## 0. What was built

| Path | What it is |
| --- | --- |
| [`llm/gemini.py`](llm/gemini.py) | The provider. Async, on `google-genai` 2.14.0, against Vertex `us-central1`. |
| [`llm/types.py`](llm/types.py) | `Usage`, `Completion`, `CompletionRequest` — vendor-neutral. |
| [`llm/errors.py`](llm/errors.py) | Retryable / terminal / content-blocked taxonomy. |
| [`llm/retry.py`](llm/retry.py) | Backoff policy, and the per-request retry history the load test needs. |
| [`llm/concurrency.py`](llm/concurrency.py) | `StaticLimiter` (shipped) and `AdaptiveLimiter` (benchmarked, lost). |
| [`llm/together.py`](llm/together.py) | The existing provider, migrated. Mocked tests only — no API key was available. |
| [`bench/`](bench/) | Load harness: workloads, closed- and open-loop drivers, client probe, analysis, charts. |
| [`bench/results/runs.zip`](bench/results/) | All 38 runs, 15,826 request records. Every number here comes from it. |

103 tests (96 offline, 7 opt-in live). CI runs the suite on Python 3.11–3.14.

---

## 1. Behavior under load

### Sustained: the number I would actually plan against

10,301 requests over 10 minutes at concurrency 16 — **zero errors, zero 429s**:

| Minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p50 | 0.88 | 0.87 | 0.87 | 0.85 | 0.85 | 0.88 | 0.91 | 0.88 | 0.90 | 0.90 |
| p99 | 2.15 | 2.14 | 2.14 | 2.13 | 2.13 | 2.18 | 2.25 | 2.23 | 2.26 | 2.26 |

**~1,030 successful answers/min sustained.** Not one of the 10,301 requests
exceeded 5s.

There *is* a small drift, and I originally called this "zero drift" — wrong.
Median latency rises 3.2% between the first and second halves (0.8664s →
0.8937s, Mann-Whitney z = −3.69, p ≈ 2×10⁻⁴) and goodput falls 3.4%. The trend
is real and statistically unambiguous; it is also operationally negligible. Both
statements belong in the same sentence.

### Concurrency sweep (warm pool)

![concurrency sweep](bench/results/sweep_warm.png)

| Concurrency | Goodput | p50 | p95 | 429s | window |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 54/min | 0.92s | 1.96s | 0 | 110s |
| 2 | 125/min | 0.98s | 1.57s | 0 | 48s |
| 4 | 248/min | 0.93s | 1.58s | 0 | 24s |
| 8 | 363/min | 0.96s | 1.79s | 0 | 17s |
| 16 | 865/min | 0.92s | 1.86s | 0 | 13s |
| 32 | 1,522/min | 1.04s | 1.93s | 0 | 15s |
| 64 | **3,074/min** | 1.08s | 2.05s | 0 | **15s** |

**I am reporting p95, not p99, for this table.** At n=100 a nearest-rank p99 is
the second-largest sample — a single outlier away from meaningless. Bootstrapped
95% CIs for p99 at c=1 and c=8 are 6.8s wide; at c=16/32/64 (n=192/384/768) they
are ~0.2s wide. Quoting a p99 at n=100 would have been false precision, and my
first draft did exactly that.

Three honest qualifications on the headline:

- **It is not linear.** A log-log fit gives slope 0.946, and per-worker goodput
  falls from 62/min at c=2–4 to 48/min at c≥8 — a 23% efficiency loss.
- **There is a mild knee, around c=32.** Mean clean service time rises 18% from
  c=4 to c=64 (0.951s → 1.123s) and p95 rises 30%. "No latency penalty" was
  wrong; the penalty is modest, not absent.
- **The windows are 13–17 seconds** at c≥8 — roughly 12 request-generations.
  Ramp and drain effects are ±10–26%, the same magnitude as some of the effects
  being read off the curve. Total wall-clock at c≥32 across all 38 runs is
  **90 seconds**. That is not enough to claim 3,074/min as a capacity.

**What I would say to an SRE: plan for ~1,000/min sustained per client, which is
measured; treat 3,000/min as a burst that has not been validated for duration.**

### Headroom: what I found, and what I could not find

The brief asks for headroom "or lack thereof". Directly:

| Question | Answer |
| --- | --- |
| Proven sustained headroom | **~1,030 answers/min per client**, 10 minutes, zero errors |
| Proven burst headroom | 3,074/min, but only for 15 seconds |
| Throttling encountered | **3 × 429 in 15,826 requests (0.019%)**, all at c≤8, none above |
| Where the ceiling is | **Not found.** Goodput was still climbing at c=64 |
| What was actually binding | **My own limiter**, not Vertex — and not the client either (event-loop lag ≤19ms, 27 of 1,048,576 fds) |

So the honest shape of the answer is: **I never reached a limit belonging to the
service.** At every level tested, the binding constraint was the concurrency I
chose to allow. That is a genuinely comfortable result for the workload
Evertune would point at this — but it is a statement about a 33-minute window
on one project, and dynamic shared quota gives no published number to check it
against. The headroom is real; its durability is unmeasured.

The three 429s are themselves informative: they arrived at concurrency 2 and 8,
*not* at 32 or 64. Throttling under DSQ did not correlate with my offered load,
which is what you would expect from a pool allocated against global demand
rather than a per-project rate limit.

### These numbers are server-bound, and here is the proof

![client health](bench/results/client_health.png)

A load test can only claim to have found the *service's* limit if it can rule
out having found the *client's*. Throughout the soak: **event-loop lag p50 1.2ms
/ max 19ms**, and **peak 27 file descriptors against a 1,048,576 soft limit**.
Across all 38 runs the worst lag is 18.9ms and the worst fd count is 76. The
latency numbers are not padded with client scheduling delay, and connection
errors are not lurking behind an fd ceiling.

### Coordinated omission: the detector was built, then never loaded hard enough

| Rate | n | Achieved | p50 | p95 | Arrival queue delay p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 rps | 50 | 50.0/min | 0.93s | 2.13s | 0.001s |
| 2 rps | 98 | 97.0/min | 0.93s | 1.65s | 0.001s |
| 4 rps | 226 | 223.0/min | 0.95s | 1.92s | 0.001s |
| 8 rps | 463 | 448.1/min | 0.91s | 1.92s | 0.001s |

**p95, not p99** — three of these four cells have fewer than 300 samples, where
a nearest-rank p99 is set by one of the largest observations. I quoted p99 here
in an earlier draft while suppressing it elsewhere for exactly that reason.

I built an open-loop driver (Poisson arrivals, independent of service state)
specifically to catch closed-loop testing flattering the tail, and argued it
"licenses trust in every other number in this document." Two problems, both mine:

1. **The maximum rate tested was 8 rps against a demonstrated 51 rps** — about
   15% utilization. Coordinated omission is a saturation phenomenon. Finding no
   queueing at ρ≈0.15 is close to tautological.
2. **`queue_delay_s` was measured before limiter admission**, so it could only
   ever see asyncio task-dispatch lag, not service backpressure. Its values sit
   in the same range as the independently-measured event-loop lag, which is the
   tell. I have since added `admission_wait_s`, recorded *inside* the limiter
   slot, which is the measurement that can actually see it.

**So this section is a null result from an under-loaded test, not a clean bill
of health.** The real experiment — an open-loop rate sweep to ~50 rps with the
limiter opened up — is the first thing I would run next.

---

## 2. What I learned about this model

### Latency is decode rate, not "thinking"

![latency vs reasoning tokens](bench/results/reasoning_latency.png)

This is the finding I got wrong first and consider the most useful now.

My initial claim was "latency is 98% explained by reasoning-token count." Three
things were wrong with it: 98% was r quoted as r², the r came from pooling four
deliberately-different budgets, and the mechanism was mis-attributed. Within a
*fixed* 512-token budget, reasoning tokens explain only 11% of latency variance
(r = 0.326).

Regressing across both regimes tells a cleaner story:

| Population | Predictor | n | r | slope | implied rate |
| --- | --- | ---: | ---: | ---: | ---: |
| thinking **off** | visible output tokens | 440 | 0.943 | 7.60 s/1k | 132 tok/s |
| thinking **dynamic** | reasoning tokens | 60 | 0.977 | 6.73 s/1k | 149 tok/s |
| **both together** | **total output tokens** | **620** | **0.980** | **6.30 s/1k** | **159 tok/s** |

**Latency ≈ 0.4s + 6.3s per 1,000 generated tokens, whether or not you ever see
them.** Thinking tokens decode at the same rate as visible ones. That is a more
general and more actionable statement than "thinking is slow": it means you can
predict latency from a token budget alone, and it means the lever is *token
count*, not a special thinking setting.

It also explains the class of mystery this started as. A reasoning model
produces a heavy-tailed latency distribution *at concurrency 1*, and to anyone
not recording `thoughts_token_count` it looks like backend instability. Two easy
mistakes compound it: never setting `thinking_config` (dynamic thinking is the
default), and reading `candidates_token_count` without `thoughts_token_count` —
which hides both the latency driver and most of the bill.

### The cost of thinking

![thinking isolated](bench/results/thinking_isolated.png)

Matched populations: same workload, same concurrency, cap 4096 so it cannot
interfere, n=60 each, **100% success in every arm**.

| `thinking_budget` | p50 | Goodput | Reasoning share | Cost / answer |
| --- | ---: | ---: | ---: | ---: |
| **0** | **0.86s** | 454/min | 0% | **$0.000246** |
| 512 | 3.62s | 121/min | 74.8% | $0.001328 |
| 2048 | 7.60s | 57/min | 89.3% | $0.002974 |
| −1 (dynamic) | 6.89s | 64/min | 88.7% | $0.002580 |

**Thinking off is 8.03× faster and 10.48× cheaper per answer.** I previously
wrote "11× cheaper" — that was a ratio of two already-rounded display values.

I also previously listed "7× more throughput" as a third independent win. It is
not independent: at fixed concurrency, goodput ≡ concurrency / mean latency, so
the 7.1× throughput figure *is* the latency figure. Worse, throughput can be
recovered by raising concurrency — the service absorbed 64 concurrent without
complaint. **The durable cost of thinking is tokens, not throughput.**

One genuine surprise: **`thinking_budget=-1` ("dynamic") is not frugal.** It
spent 88.7% of output tokens on reasoning, statistically indistinguishable from
a hard 2048 budget. It is also what you get when you pass no `thinking_config`
at all, so the out-of-the-box configuration is the expensive one.

### `thinking_budget` and `max_output_tokens` are one allowance

![thinking vs cap collision](bench/results/thinking.png)

The same budgets against `max_output_tokens=512`:

| `thinking_budget` | Total output | Visible | Reasoning | Truncated |
| --- | ---: | ---: | ---: | ---: |
| 0 | 90 | 90 | 0 | 0/60 |
| 512 | 505 | 101 | 390 | 30/60 |
| 2048 | 508 | **20** | 488 | **59/60** |
| −1 | 508 | **20** | 488 | 56/60 |

Total output clamps at ~508 in every case: **thinking is drawn from the
`max_output_tokens` allowance.** At budget 2048 against a 512 cap, thinking took
488 tokens and left 20, truncating 98% of responses — billed in full.

Precision matters here and my first draft overstated it. Those responses were
**not empty**: they contained a ~20-token fragment, which the harness classifies
`truncated`, not `empty`. And the cost-per-usable-answer ratio rests on **one
surviving request in 60**, so ≈314× is an order-of-magnitude statement, not a
measurement.

**Rule: `max_output_tokens` must exceed `thinking_budget` plus your longest
expected answer.** Nothing in the API warns you, and the default (`-1`) behaves
like a budget larger than any cap you would plausibly set. This was a bug in my
own experiment before it was a finding.

### Failure modes that return HTTP 200

| Cause | `finish_reason` | Text? | Billed? | Observed here |
| --- | --- | --- | --- | --- |
| Thinking consumed the output budget | `MAX_TOKENS` | fragment | Yes | **219 times** |
| Answer longer than the cap, thinking off | `MAX_TOKENS` | partial | Yes | **28 times** |
| Safety / recitation / blocklist / SPII | `SAFETY` etc. | No | Partly | **never** |
| Prompt rejected before generation | *(no candidate)* | No | — | **never** |

The first two rows share a `finish_reason` but are different bugs with
different fixes, so they are counted separately: 219 truncations came from runs
with a thinking budget set, and 28 from `payload-tight_budget`, which had
thinking fully disabled and simply asked for more answer than its 64-token cap
allowed. Reporting the 247 total against the thinking row would have attributed
a cap-sizing problem to reasoning.

Being straight about the last column: **in 15,826 requests I observed exactly
two outcomes — 15,579 `ok` and 247 `truncated`.** No safety block, no empty
response, no error. The bottom two rows are documented from the API surface and
the type mapping, not measured. The type system handles them (`answer` is
`str | None` with a typed finish reason, so a type checker rejects
`completion.answer.strip()`), but I have not seen them fire.

Truncation is not only a thinking problem: the `tight_budget` workload truncated
**70% of responses at a 64-token cap with thinking fully disabled**.

### Streaming — retracted, not measured

My first draft claimed "streaming cannot hide thinking latency," citing TTFT of
2.56s against a 2.58s response. **That number comes from 3 successful requests
out of 40**, because the streaming run used the 512-token cap with dynamic
thinking — the exact budget-collision configuration I condemn above and exclude
elsewhere. When thinking consumes 488 of 508 tokens and ~20 visible tokens
remain, TTFT equals total latency *by construction*. The experiment measured its
own misconfiguration.

What is measured and does hold: **with thinking off, the first visible token
arrives 69% sooner than the complete response** (TTFT p50 0.31s against a 1.01s
total, n=40, all successful).

One caveat on that number, which I had stated too strongly as "perceived
latency": `complete()` buffers the whole stream and returns a single
`Completion`, so **no caller can actually act at 0.31s** — nothing is yielded
until the stream ends. The measurement is service-side: when the first token
reached this process. It is the *lower bound* a streaming interface could
deliver, not a latency anyone experiences today. Exposing that interface is a
small change and listed under next steps; until then the honest claim is about
token arrival, not user experience.

The interesting question — whether streaming helps when thinking is on — needs a
rerun at cap 4096, where ~116 visible tokens remain and a real TTFT gap can
exist. At the measured decode rate that tail is ~0.8s of a ~6.9s response, so I
would *expect* a small but non-zero benefit, not the 1% I published. I am not
claiming that number; I am saying the experiment was invalid and naming the one
that would settle it.

### Input tokens are nearly free; output tokens are everything

Measured token counts, not the planner's estimates (my first draft quoted the
planner constants — 2,200 and 900 — for a table in a section promising
measurement):

| Workload | Input | Output | p50 |
| --- | ---: | ---: | ---: |
| short | 55 | 94 | 1.05s |
| long_input | **1,639** | 76 | **1.06s** |
| long_output | 72 | **701** | **5.67s** |

A **29.7×** increase in input tokens moved p50 by 0.01s. Prefill is effectively
free in latency terms; only the bill moves. Generous RAG context is cheap — a
useful thing to know before optimizing the wrong end.

### What surprised me, relative to other LLM APIs

Five things behave differently here than the OpenAI- and Anthropic-shaped APIs I
have worked with. The first two are measured in this dataset; the rest are
API-surface differences, cross-referenced in [PROVIDERS.md](PROVIDERS.md).

**1. There is no published rate limit, and no rate-limit headers.** Every other
major vendor publishes a per-key limit and returns your remaining budget in
response headers, so you can see how close to the edge you are and pace
yourself. Dynamic shared quota gives you neither. You cannot know your capacity
except by measuring it, and the measurement expires — which is why this document
timestamps its throughput numbers instead of quoting them as properties.

**2. The 429s carried no `Retry-After`.** On all three throttled attempts the
backoff fell through to my own jittered ladder (sub-100ms), meaning no usable
server hint was present. Both OpenAI and Anthropic return `retry-after` on
throttling. n=3 is a thin sample and I would not generalize it hard, but the
retry policy here cannot assume server guidance the way it could elsewhere.

**3. Reasoning tokens are drawn from the output cap.** On OpenAI, reasoning
tokens and `max_completion_tokens` are separate budgets, so raising the
reasoning effort cannot starve your answer. On Vertex — and on Anthropic — they
share one allowance, which is how `thinking_budget=2048` against a 512 cap
destroys 98% of responses. Coming from an API where these are independent, this
is the single most expensive assumption to carry over unchanged.

**4. The expensive setting is the default.** Passing no `thinking_config` gets
you dynamic thinking, which spent 88.7% of output tokens on reasoning. Most APIs
default to their cheap path and make you opt in to the expensive one. Here the
default costs ~10× per answer and ~8× the latency, silently.

**5. `usage_metadata.traffic_type` is better than anything I have seen
elsewhere.** Vertex tells you *per response* which capacity pool served it —
`ON_DEMAND`, `ON_DEMAND_PRIORITY`, `ON_DEMAND_FLEX`, or
`PROVISIONED_THROUGHPUT`. That turned "are we on shared quota?" from an
assumption into a measurement (all 15,826 requests: `ON_DEMAND`), and it is how
you would verify Provisioned Throughput is actually serving you after paying for
it. No other vendor I have used exposes this, and it is the feature I would most
want copied.

One non-surprise worth stating, because it cuts against the reputation: **safety
blocking was a non-event.** Zero blocks in 15,826 brand-analysis requests. The
HTTP-200-with-no-answer shape is real and the code handles it, but on this
workload it never fired.

### Operational details

- **`vertexai=True` is now legacy.** In `google-genai` 2.14.0 it is documented
  as "Legacy flag for `enterprise`" — Vertex AI is being rebranded to Gemini
  Enterprise Agent Platform. This code uses `enterprise=True`.
- **`usage_metadata.traffic_type`** reports the serving tier per request. All
  15,826 requests came back `ON_DEMAND`, which *confirms* rather than assumes
  dynamic shared quota — and is how you would verify provisioned throughput is
  actually serving you after buying it.
- **The SDK's retry facility is off by default and dangerous to half-enable.**
  `retry_options=None` means `stop_after_attempt(1)`, but a bare
  `HttpRetryOptions()` — easy to pass while setting timeouts — silently enables
  **5 attempts across 408/429/5xx**, absorbing throttling below your
  instrumentation. `tests/test_contracts.py` asserts it stays disabled.
- **Model version: not observed.** I expected Vertex to report a pinned
  `-002` version behind the alias. **Every one of the 15,826 records reports
  `gemini-2.5-flash`** — either `model_version` was absent or it echoed the
  alias. `Completion.model` records whatever is served, but on this evidence the
  drift-detection value is unproven.
- **IAM**: `roles/aiplatform.user` alone is not enough for
  `gcloud auth application-default set-quota-project`, which needs
  `serviceusage.services.use`.

---

## 3. Decisions and tradeoffs

### Where Gemini did not fit the existing pattern

The brief said to deviate where the model does not fit the existing providers,
and say why. Four places, in order of how much they mattered:

**1. The system prompt is not a message.** [`llm/together.py`](llm/together.py)
passes it as a chat turn with `role="system"`. Vertex has a dedicated
`system_instruction` field on the generation config, and folding the system
prompt into `contents` instead measurably changes behavior. This is a genuine
API-shape difference rather than a stylistic one, and it is pinned by a test
asserting the prompt never appears in `contents`.

**2. Thinking is a first-class request parameter, defaulted off.** There is no
analogue in the Together provider because that model has no reasoning budget.
Left alone, 2.5 Flash spends an unbounded, per-request-variable number of
tokens before emitting a visible character — and it bills them at the output
rate. Making it a parameter rather than a constant is what let the cost be
measured (§2) instead of assumed.

**3. Empty responses are a return value, not an exception.** Vertex returns
HTTP 200 with no usable text in routine cases. The original `SimpleResponse`
declares `answer: str`, so those cases had nowhere to go. `complete()` returns
`Completion(answer=None, finish_reason=...)`; a safety block is a model outcome,
not a transport failure, and raising would both conflate it with network errors
and make it invisible to a harness that must count it.

**4. The SDK's own retries are explicitly disabled.** `google-genai` ships a
retry facility that is off when `retry_options is None` — but a bare
`HttpRetryOptions()`, easy to pass while setting a timeout, silently enables 5
attempts across 408/429/5xx. That would absorb throttling below the
instrumentation and make this entire load test report a near-zero error rate
while the backend shed load. Retries live in [`llm/retry.py`](llm/retry.py)
where attempts are counted and returned.

### Reshaping the interface

The original `LLM` returned `SimpleResponse(answer: str, input_tokens,
output_tokens)`. Thinking tokens have nowhere to go in that shape, `answer: str`
cannot represent a truncated-to-nothing response, and a constant `parallelism()`
is the wrong shape against a quota pool with no published size.

`ask_generic_question()` remains as a shim. **One correction to an earlier
claim:** I originally wrote that the refactor "cannot silently break a caller."
It could — `complete()` was `@abstractmethod`, which meant an existing provider
implementing only the old two methods could no longer even be instantiated.
`complete()` now raises `NotImplementedError` instead, so legacy subclasses
construct and keep working. One behavior change remains and is deliberate:
`ask_generic_question` raises on a blocked response rather than returning an
empty string, because the legacy signature promises `str`.

**Content blocks return rather than raise.** A safety block is a model outcome,
not a transport failure; raising pushes callers toward a `try/except` that
treats "the model declined" like "the network failed", and makes blocked
responses invisible to a harness that must count them.

### The adaptive limiter lost — and the experiment was rigged

![limiter](bench/results/limiter.png)

| | Start | End | Goodput | p95 |
| --- | ---: | ---: | ---: | ---: |
| static | 64 | 64 | 2,508/min | 2.21s |
| AIMD | 16 | 29 | 1,107/min | 14.67s |

I originally reported this as "56% less goodput, and the data explains why." The
data explains something narrower, and the arithmetic is damning:

**AIMD raises its limit by 1 after `limit` consecutive successes. Climbing from
16 to 64 therefore requires Σ(16..63) = 1,896 successes. The run was 300
requests.** The experiment was 6.3× too short for the two arms to ever reach the
same operating point. Mean admitted concurrency was 20.4 against the control's
64 — and 20.4/64 ≈ the reported 56% gap. **The result restates the concurrency
sweep; it says nothing about adaptive control.** There were also zero 429s in
either arm, so the multiplicative-decrease path — the entire reason AIMD exists
— never executed outside a unit test.

What I do still believe, on reasoning rather than this experiment: a
**pessimistic** limiter (start low, probe up) is the wrong shape here. That is
right for TCP, where a sender cannot know path capacity. Against DSQ, the
failure mode is a rare throttling episode over a baseline of abundant capacity,
so you pay the ramp cost continuously to insure against something infrequent. An
**optimistic** limiter — start at the ceiling, cut hard on the first 429, recover
additively — inverts the initial condition. I did not test it, because with zero
429s all session it would have tied.

**Recommendation: ship `StaticLimiter`.** `AdaptiveLimiter` stays in the tree
because `parallelism()` delegating to a strategy is what makes the swap a config
change, but the default is what measured better. A fair rematch needs ≥2,000
requests or an AIMD seeded at the ceiling, in a genuinely throttled window.

### Reporting two error rates

- **Offered-attempt error rate** — failed attempts / all attempts. What the
  service did.
- **Delivered failure rate** — requests with no usable answer / all requests.
  What the caller experienced.

`payload-tight_budget` is the case that proves the point: **0.0% offered-attempt
error rate, 70.0% delivered failure rate, 81.3% wasted spend.** Any single
"error rate" reports that run as perfect.

---

## 4. What I got wrong

An adversarial review pass over this work found more than I expected. Recording
it because the corrections are more informative than a clean narrative.

**Claims I had to retract or restate:**

- *"Latency is 98% explained by reasoning tokens."* Wrong three ways: r vs r²,
  pooled across conditions, and mis-attributed. The corrected finding — latency
  is a function of *total* generated tokens at ~159 tok/s — is better.
- *"3,074 answers/min."* Real, but a 15-second burst. Sustained is ~1,030/min.
- *"Zero drift."* +3.2% median over 10 minutes, p ≈ 2×10⁻⁴.
- *"Streaming cannot hide thinking latency."* n=3, on a population I exclude
  elsewhere. Retracted.
- *"98% of responses… no answer."* They had ~20-token fragments. Zero fully
  empty responses were observed in the entire dataset.
- *"37× more input tokens"*, *"11× cheaper"*, *"321×"* → 29.7×, 10.5×, ≈314×.
  Two of those came from transcribing planner constants into a measured table.
- *"Vertex serves a pinned `-002` version."* Never observed.
- *"No coordinated omission."* Tested at 15% of capacity with a metric that
  could not see admission queueing.

- *Every dollar figure was half what it should have been.* The rate card used
  $0.15/$1.25 per million tokens for Flash — those are the **Batch API** rates,
  exactly 50% of the $0.30/$2.50 charged for the `generate_content` calls this
  integration actually makes. My own instrumentation had the answer all along:
  all 15,826 records report `traffic_type = ON_DEMAND`. Total spend was $4.61,
  not $2.30. Every *ratio* in this document is unaffected, because the same
  wrong rate applied to both sides of each comparison — which is also why
  nothing internally inconsistent ever surfaced.

**Bugs the review found in the code, since fixed:**

- Cost was frozen into each record at run time, so correcting the rate card
  would not have fixed the archive. Analysis now derives cost from token counts
  at read time — rates get corrected, token counts are facts — and
  `record.cost_usd` remains only as an audit trail of what was believed then.
- `_merge_chunks` silently discarded the entire streamed answer when the final
  chunk carried no parts — a shape Vertex genuinely emits. Latent, because the
  committed runs happened to have text on the last chunk.
- `aclose()` probed for `close` on the async client, which exposes `aclose`, so
  it closed the *sync* pool and leaked the one every request used.
- The harness recorded every failed request as exactly one attempt (a guard that
  could never fire), and `analyze.py` then over-counted attempts, failures, and
  429s by one per errored request — in the very metric this project argues for.
- The limiter fed *all* retryable errors to its congestion signal, so
  client-side transport failures would make it throttle itself.
- Retries were counted through a `ContextVar` whose documented isolation
  property does not hold: a single `capture_retries()` around a `gather` merged
  every request's history into one list. Now returned per-request.

**Three hypotheses proposed and rejected.** My first sweep showed a fat tail
(2.4% over 5s). I proposed server-side variance, then cold-start, then
closed-loop load shape. Each died: the slow requests were not clustered at run
start, and the soak is closed-loop, the largest run in the dataset, with the
best tail in it (0 of 10,301 over 5s). Re-running warm collapsed p99 to a flat
~2.4s — consistent with connection establishment, but the rerun also happened
later in the session, so **pool warmth and time-of-session remain confounded.**
The operational conclusion is unaffected: build one client and keep it.

**My cost gate had a real defect.** The soak estimated 1,200 requests and issued
10,301, costing $2.54 against $0.62. Duration-bounded runs cannot be priced from
a guessed throughput. Fixed, and the estimate now derives from measured rate.

---

## 5. Limitations

- **One region, one project, 33 minutes.** Dynamic shared quota allocates from a
  global pool against real-time demand, so throughput is a property of a window.
  **I did not measure that variation** — three 429s in 15,826 requests, and the
  one large throughput swing is confounded with pool warmth. The claim that DSQ
  numbers need a timestamp is architectural, not something this data
  demonstrates.
- **Throughput was measured; quality was not.** Whether thinking improves
  answers on Evertune's actual task is the question that decides whether
  `thinking_budget=0` is right, and this exercise does not answer it.
- **Six of the ten experiments ran a cold connection pool per arm.** Only
  `warmsweep` and `thinking2` shared a warm client, because those two were built
  after the cold-pool problem was identified. The `payload`, `streaming`,
  `limiter`, `thinking` and `openloop` numbers therefore carry some connection
  establishment inside each arm — the same confound that invalidated the first
  sweep, at smaller scale since those arms are 40–300 requests rather than 12.
  Comparisons *within* an experiment are affected roughly equally arm to arm, so
  the directional conclusions stand; the absolute latencies are slightly
  pessimistic. `warm_client` now defaults to True so this cannot recur, but the
  committed runs predate that.
- **One client, one machine.** No test of multiple clients sharing a project's
  quota, which is the realistic production shape.
- **The 429 path is barely exercised.** Three 429s means the retry logic is
  validated by unit tests, not by production conditions.
- **Together is unverified.** No API key was available; mocked tests only. One
  deliberate behavior change: the original sent the user turn before the system
  turn, which these models are not trained for. Corrected and pinned by a test.

---

## 6. What I would do before production

**Before shipping**

1. **Set `thinking_budget=0` explicitly** and validate answer quality against it
   — 8× latency and 10.5× cost. If quality needs thinking, budget it and raise
   `max_output_tokens` well above it.
2. **Assert `max_output_tokens > thinking_budget + expected answer length`** at
   construction. The misconfiguration is silent and destroys most responses.
3. **Alert on `finish_reason`, not status codes.** Truncation and safety blocks
   are HTTP 200.
4. **Ship the static limiter**; keep the adaptive one behind a flag.
5. **One long-lived client per process** — worth 37% throughput and the entire
   latency tail in my data.

**Before trusting it at scale**

6. **Re-run the open-loop sweep to ~50 rps** with the limiter opened up, using
   `admission_wait_s`. This is the experiment my coordinated-omission section
   should have run.
6b. **Expose a streaming interface on the provider** so TTFT becomes a latency a
   caller can actually act on, rather than a service-side lower bound.
7. **Soak at c=64 for 10 minutes** to find out whether 3,074/min survives
   duration, or whether it is bucket slack.
8. **Provisioned Throughput**, verified via `traffic_type`. Also evaluate
   `ON_DEMAND_PRIORITY` / `ON_DEMAND_FLEX`, which appear in the enum.
9. **Multi-region failover.** DSQ is allocated regionally.
10. **Repeat the sweep across times of day** — the experiment that would
    actually support the DSQ-variability claim.
11. **Model lifecycle.** Pin the served version and monitor `Completion.model`
    for drift.

**What I would most want to know**

- Does thinking improve answers on Evertune's task? The entire cost recommendation
  hinges on it.
- What does a genuinely throttled window look like? I never saw one, so the
  retry and admission-control design is unvalidated against the conditions it
  exists for.
- Where is the real ceiling? Goodput was still climbing at c=64 with the
  client's own limiter binding.
