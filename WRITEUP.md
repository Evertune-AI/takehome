# Gemini 2.5 Flash on Vertex AI: Integration & Load-Test Findings

*Terminology note: Google has rebranded this product line in its documentation as
**Gemini Enterprise Agent Platform** (all doc links in this write-up resolve there). This
document sometimes uses the term "Vertex AI" to match the legacy terminology.

## Approach

The work was documentation-first. Before writing any code, the goal was to understand three
things from primary sources: the model's documentation ([Gemini 2.5 Flash on Vertex AI](
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/2-5-flash) —
thinking tokens, usage metadata, supported parameters), the client documentation (the
[google-genai SDK](https://github.com/googleapis/python-genai)'s async API, defaults, and
best practices), and the pricing/rate-limiting model ([Agent Platform pricing](
https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#gemini-models-2.5),
[Standard PayGo usage tiers](
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo), TPM-denominated
baselines, [Google's published 429-handling guidance](
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deploy/error-code-429)). API details were
cross-checked against the `gemini-api-dev` agent skill (installed locally at
`~/.agents/skills/gemini-api-dev`, which indexes the official Gemini API docs via
https://ai.google.dev/gemini-api/docs/llms.txt). Only then: prove the integration works
end-to-end with a live smoke test, and only after that put it under load.

On workload design: knowing Evertune's context — giving brands insight into how AI answers
talk about them — I wanted a workload that could answer questions *about answering
questions*: how does the model talk about brands when asked for recommendations? I chose
robot vacuums partly because I find them genuinely interesting, but mostly because the
category fits the analytical shape well: the products keep getting better, there are many
factors that make one better for a given individual than another (pets, floor types, budget,
home size), and the brand landscape mixes legacy brands (iRobot/Roomba, Shark) with newer
challengers (Roborock, Dreame, Eufy, Narwal) — so "which brand does the model recommend, and
how often" is a real question with a non-obvious answer. I was also deliberately attuned to
the probabilistic nature of what we'd want out of these prompts: **one answer doesn't paint
the full picture.** A brand-analytics product needs the *distribution* of answers. That conviction shaped several downstream decisions: temperature 1.0 as the
default (sampling the distribution, not collapsing it), ten varied phrasings of the same
intent rather than one frozen prompt, brand-mention extraction as a first-class quality
metric, and eventually the candidate_count and temperature experiments, which directly
measure how answers spread across brands.

On load-testing philosophy: in a normal engagement, I would approach this with a framework
like k6 against a production-like environment — replicating real application behavior
across horizontally scaled replicas, and separately determining the vertical capacity of a
single client instance. I have used this strategy in the past to identify and fix the
bottlenecks that would have prevented us from hitting our target "acquisition" load, and
from that evidence to estimate the horizontal scale, cost, and expected latencies of the
system under the target traffic.

This project did not offer the ability to test across horizontally scaled replicas, but the
same discipline applies to a single instance: identify the limitations of one client (given
my local machine's resources) as well as the limitations of the service (Google's Generative
AI / Gemini 2.5 Flash APIs). To be explicit about the object of the test: **the system
under test is my implementation of this provider — its SDK configuration, connection
management, and retry/timeout behavior — exercised against a live external dependency.**
The Gemini API's own limits aren't the subject — they're just the terrain. The goal
was: **push a single instance of this client implementation to the edge of my machine's
limits while understanding how the real API behaves under that pressure, so that when a
client does approach its limit, we know the implementation won't fall over — and when
something does give, we can say which layer it was: my implementation, the network, or
the API.** The concrete expression of that goal in
this codebase is `parallelism()`: the `LLM` interface asks every provider to advertise how
much concurrency one instance can sustain, and I explicitly set out to determine an
appropriate value for this implementation — and to push it as high as my local client and
machine would allow. The worry from the outset was that "testing at scale" locally would
end up testing my machine more than the implementation, so every experiment was designed to
keep the layers separable — an event-loop lag monitor to expose client-side saturation, and
server-signed signals (429s) to attribute failures correctly. That discipline paid off
directly: the first ramp's "apparent API collapse" turned out to be a client-side SDK
default (100-connection pool) — a limit of my own configuration, not the network or the
API — and every subsequent result was interpreted through that layering.

## TL;DR

The integration works and holds up — with caveats that have nothing to do with the model
and everything to do with configuration. Out of the box, the google-genai SDK silently caps
a single client at ~12 requests/sec (default 100-connection pool ÷ ~8s latency); fixing that,
a single instance sustains 50 rps with flat latency on the `us-central1` endpoint and
100 rps on the `global` endpoint. My favorite finding: `candidate_count=5` delivers
5× the answers at identical latency and ~8% lower cost per answer, and pushed clean throughput
to 250 answers/sec — evidence that Vertex's rate walls are partly request-denominated, not
purely token-denominated.

## The integration

`llm/gemini.py` implements `Gemini(LLM)` using the **google-genai SDK** (the current,
supported SDK; the older `google-generativeai` is deprecated). Key decisions:

- **Auth via Application Default Credentials**, not an API key: locally `gcloud auth
  application-default login`, in production an attached service account. Configuration via env vars:
  `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `global` — load tests showed the
  global endpoint absorbs measurably more load; pin a region e.g. `us-central1` if regional
  processing is required), `GEMINI_MODEL`
  (default `gemini-2.5-flash`), `GEMINI_PARALLELISM`, `GEMINI_REQUEST_TIMEOUT_S`.
  The connection pool is not independently configurable — it is derived from
  `parallelism()` at 2.5× (see Finding 1 for why).
- **System prompt as `system_instruction`** in per-request config (not a chat message) —
  the genai SDK's idiom.
- **`output_tokens = total_token_count - prompt_token_count`**: Gemini 2.5 Flash is a
  thinking model, and thinking tokens are billed as output. Counting only
  `candidates_token_count` would understate cost.
- **Custom `httpx.AsyncClient` with explicit pool limits** (see findings — this was the
  single most important fix).

## Methodology

Harness: `loadtest/harness.py` — an **open-loop step ramp** (fixed arrival rate per step;
arrivals don't wait for responses, so overload shows up instead of being absorbed).
60s holds per step (TPM is accounted per minute), jittered-uniform pacing within each step
(Google documents sharp per-second bursts as a throttling trigger even under per-minute
limits), and two stop conditions: >5% errors in a step, or p99 latency >5× the first step's
p99. Per-request JSONL records enable offline analysis; an event-loop lag monitor detects
when the client (my machine) itself is the bottleneck.

Workload: a shopping-assistant system prompt ("recommend products the way a search engine's
AI overview would") plus 10 varied robot-vacuum questions — a stand-in for Evertune's
brand-tracking traffic. Temperature 1.0 unless stated. ~41 input tokens, ~950 output
tokens per answer (thinking included).

**Limitations (honest caveats):**
- All runs from a single laptop over residential internet; absolute latencies include
  network RTT and would be lower from same-region GCP.
- Above ~75 rps the single Python process saturates (event-loop lag up to 50s); latency
  percentiles at 75+ rps are partly client-side queueing. Error counts remain valid
  (429s are server-signed).
- PayGo capacity varies over time; cross-run comparisons carry that variance.

## Experiment log

Chronological walkthrough of what was run, what it showed, and what it drove. Raw data for
every run is in `results/`.

*A note on units, because two different quantities get conflated easily:* **rps** (requests
per second) is the *arrival rate* the harness drives — how fast new requests are fired.
**parallelism()** is *concurrency* — how many requests a single provider instance can have
in flight at once, which is what the `LLM` interface advertises to its callers. They are
not interchangeable, but they convert through Little's law: in-flight = rps × latency
(e.g. 50 rps at ~8s average latency ≈ 400 in-flight). The "*parallelism() implied*" lines in
each entry do exactly that conversion from the measured sustainable rps. (k6 calls the
concurrency side "virtual users". In this case, a VU is essentially one incoming question waiting for an
answer and its arrival-rate executors are the open-loop equivalent of this harness, so a
future k6 test of this provider would size VUs to `parallelism()` per replica.)

**1. Live smoke test (1 request, regional).** Proved the integration end-to-end before any
load: ADC auth, correct region, token usage populated. *Drove:* the baseline config the rest
of the work built on. *parallelism() implied:* n/a — nothing to derive from one request.

**2. Baseline ramp (1→2→5→10 rps, regional; 1,080 requests).** Established healthy
numbers: p50 ≈ 7.7s, ~950 output tokens/answer, 100% brand-mention rate.
Surprise: 7 scattered 429s even at 1 rps, decreasing as load rose — first evidence that
PayGo 429s are contention noise, not quota. *Drove:* the reference baselines every later
degradation was measured against, and the realization that the docs' "429 ≠ quota" framing
applies to this project. *parallelism() implied:* ~80–100 (10 clean rps × ~8s).

**3. Ramp v1 (10→100 rps, stock SDK config; ~10,800 requests).** I expected 80–100 rps to
hold up — and if it didn't, I expected the failure to look like 429 errors. Instead, errors
stayed near zero while latency exploded well below that load:

| Step | Requests | Errors | p50 | p95 | Max |
|---|---|---|---|---|---|
| 10 rps | 600 | 1× 429 | 6.6s | 9.8s | 21s |
| 20 rps | 1,200 | 0 | 17.7s | 28.1s | 37s |
| 50 rps | 3,000 | 0 | 109.8s | 189s | 198s |
| 100 rps | 6,000 | 9 (mostly conn/read) | 242.5s | 432s | 453s |
| 200 rps | — | never finished (killed at 30 min) | | | |

The failure had already begun at 20 rps. That shape — latency multiplying while rejections
stayed absent — didn't fit API throttling. If the service were the constraint, requests
should have been refused; instead they were *waiting* somewhere, and the wait was growing.
Two clues pointed at my own client as the waiting room: (1) Little's law — at 20 rps × ~8s
healthy latency, ~160 requests must be in flight, suspiciously just above the httpx default
pool of 100 connections, and the latency doubling started exactly at that step; (2) the
100-rps drain time (max 453s) matched the queueing arithmetic (6,000 requests through 100
slots at ~8s each ≈ 480s) almost exactly. Reading the SDK source confirmed the mechanism:
the async path uses a stock `httpx.AsyncClient` (default 100-connection pool) and retries
429s internally (~5 attempts, exponential backoff) — which also explained the missing
errors. Rejections *were* happening, but the retry layer was absorbing them and surfacing
them as latency rather than failures. (A third issue surfaced here too: our
`asyncio.wait_for` "timeout" proved advisory against the retry layer — thousands of
requests ran past 120s and still returned success.)

*Why raising the connection pool seemed like the logical next step:* the evidence said
requests were queuing inside my client for a connection slot before ever reaching the
network — so the binding constraint was a client-side constant, not the API. Enlarging the
pool is the direct way to push a single instance further in that situation, and it's a
cleanly falsifiable hypothesis: if the pool is the constraint, throughput rises with pool
size; if the API is the constraint, nothing changes (or 429s finally surface). Either
outcome answers the question, so it was a cheap experiment with no way to waste the run.

*Drove:* the provider's custom `httpx.AsyncClient` with explicit pool limits and an
HTTP-layer timeout (the single most important implementation change), AND a second **latency
stop condition** in the harness (p99 > 5× the first step's p99 — v1 only had the 5%-error
stop, which is why a latency-only failure mode was allowed to grind until the task was
killed).

**4. Ramp v2 (10→200 rps, fixed provider; 10,800 requests).** This run existed to answer
one question: did the HTTP client change actually improve my single instance's performance?
Same machine, same harness, same step schedule as v1 — the only variable was the provider's
connection pool (100 → 2,500) plus the HTTP-layer timeout. The side-by-side is the proof:

| Step | v1 p50 (stock 100-pool) | v2 p50 (explicit pool) | v2 error rate |
|---|---|---|---|
| 10 rps | 6.6s | 7.1s | 0.2% |
| 20 rps | 17.7s | **6.9s** | 0.2% |
| 50 rps | 109.8s | **6.7s** | 0.03% |
| 100 rps | 242.5s | 76.4s | **10% → stop** |

Latency was flat at ~7s from 10 through 50 rps — the identical 50-rps load that showed
p50 110s in v1 now ran at 6.7s with a single stray 429 in 3,000 requests. That confirmed
the v1 diagnosis completely: the ceiling had been my client's pool, not the API, and one
configuration change moved single-instance throughput at least 4× (from ~12 rps to a clean
50 rps). The run also found the *real* wall: at 100 rps, 10% of requests failed with hard
429s that had survived the SDK's internal retries, and the new stop conditions did their
job — the error stop halted the ramp at 100 and 200 rps was never attempted, instead of
grinding until killed like v1. Two honest caveats: the 100-rps latency figures are partly
client-contaminated (event-loop lag hit 52s — the first clear signal that my single
instance itself saturates above ~75 rps), and 50 rps clean was a single observation at one
point in time (see entry 5 for why that matters). *Drove:* `parallelism()` sizing
(250–400 in-flight/instance), and the layered interpretation of every later result.
*parallelism() implied:* ~300–400 (50 clean rps × ~7–8s), with the 100-rps wall being
service-side, not client capacity.

**5. Endpoint comparison (regional 50/75, then global 75/100; ~13,500 requests).**
After ramp v2 I had two questions. First: is there a viable step between 50 and 100 rps —
75 rps specifically — since 200 was clearly not worth attempting? Second: Google's docs
recommend the global endpoint for access to a larger capacity pool; does that hold up in
practice against `us-central1`? The regional run answered the first question in a way I
didn't expect: 50 rps — clean just a few hours earlier that morning — **failed at 25%
errors** (721 hard 429s), stopping the ramp before 75 was even attempted. I couldn't
separate two explanations: time-varying shared capacity (were limits stricter because
Google was under heavier load?), or the documented "acceleration limits" punishing a cold
start (v2 had ramped gradually 10→20→50; this run jumped straight to 50).

For the global run I also skipped the ramp-up, starting straight at 75 rps and pushing to
100:

| Step (global) | Error rate | p50 | p99 |
|---|---|---|---|
| 75 rps | 0.11% (zero 429s) | 48.8s* | 80.9s* |
| 100 rps | 1.85% (mostly timeouts) | 66.5s* | 139.0s* |

vs. regional at 100 rps (ramp v2): **10% errors, 377 hard 429s**. (*Latency figures are
client-contaminated — event-loop lag hit 50s at these rates — but the error counts are
server-signed and valid.) Global absorbed 100 rps where regional collapsed (at 100 rps in
ramp v2, and again at 50 rps in this run), under nearly identical client conditions. Since
the global run also started cold and held anyway, my read is that the regional failures were
the shared-capacity explanation — the global endpoint simply had a larger capacity pool than
the regional endpoint I'd tried minutes earlier.
*Drove:* the global-endpoint production recommendation (and later the
provider's `global` default), and the question that remains open regarding acceleration limits.
*parallelism() implied:* up to ~600 on global (75 clean rps × 8s) but with
the client already straining; regional's variability argues for staying ≤ ~400 regardless.

**6. Candidates probe (candidate_count=5, 10→100 rps on global; 39k answers).**
This one came straight out of the workload design: Evertune's product needs many samples of
the *same* question to measure brand-mention distributions, and I wanted to know whether I
could get more out of the client per request by asking for multiple candidates at once
instead of firing one request per sample. My hypothesis going in was that the rate wall was
token-denominated (TPM) — in which case candidates would almost nothing, since the token budget
is consumed either way. If the wall was request-denominated, candidates would multiply
throughput directly. Either answer was valuable:

| Requests/sec | Answers/sec attempted | Error rate | p50 latency | Output tokens/req | $/1k answers |
|---|---|---|---|---|---|
| 10 | 50 | 0% | 8.2s | 4,663 | $2.33 |
| 20 | 100 | 0% | 8.2s | 4,696 | $2.35 |
| 50 | 250 | **0%** | 8.3s | 4,679 | $2.34 |
| 75 | 375 | 6.4% (stop) | 22.6s* | 4,705 | $2.36 |

*client-contaminated (loop lag 33s). 

Three results stood out. First, Vertex fully honored
`candidate_count=5` on Gemini 2.5 Flash — exactly 5.0 candidates per successful request at
every step, so the API-level question ("does it even work?") was settled immediately.
Second, latency was flat at ~8.2s — statistically identical to single-candidate latency
despite generating ~4,700 output tokens instead of ~950; it seems the service generates candidates
concurrently, so per-request wall time doesn't grow with k. Third — and this refuted my
hypothesis — **250 answers/sec ran clean for a full minute** where single-candidate traffic
fell over around 100 answers/sec. The contention wall is substantially request-denominated,
not purely token-denominated, and packing candidates into fewer requests genuinely buys
throughput (~14.7M TPM sustained here vs. ~5.8M TPM failing single-candidate). Cost per
answer also improved ~8% ($2.34 vs $2.55 per 1k) because the input tokens amortize across
candidates. *Drove:* the multi-answer interface question (promoted from "worth asking" to
"worth changing") and a concrete cost/throughput lever for sampling workloads.
*parallelism() implied:* ~400 in-flight (50 rps × 8.2s) — same sizing as single-candidate,
since in-flight counts requests, not answers; candidates multiply output per unit of
parallelism, not the parallelism itself.

Two important qualifications on the candidates result. First, its usefulness is driven
*completely* by the theory that we want multiple answers to the same question for
probabilistic analysis of a brand's question — that is the entire case for it. If a use
case is truly "give me an answer to my ad-hoc question," there is absolutely no reason to
generate more than one candidate; you'd just be paying 5× output tokens for answers you'll
discard. Second, the result rests on an open statistical question: are candidates within
one request truly *independent* samples, or would N separate `candidate_count=1` requests
produce significantly different (more diverse?) answers? Candidates from a single request
share the same prompt processing and are generated concurrently, which leaves room for
correlated sampling behavior; if that correlation is material, the distribution we'd
measure via candidates is subtly different from the one we'd measure via independent
requests — and for a product whose output *is* that distribution, this needs to be measured
before candidate_count is trusted as a sampling method.

**7. Temperature sweep (0.0/0.5/1.5/2.0 at 25 rps, global; ~6,000 answers saved).**
The probabilistic framing from the workload design — *one answer doesn't paint the full
picture* — made temperature a first-class question rather than a knob. If Evertune's
product samples the model's distribution of brand mentions, then temperature is a product
decision (temp 1.0, many repeats) with a cost multiplier attached (repeats per question),
and I wanted numbers for how it affects cost, latency, and quality. I deliberately kept
this at 25 rps rather than pushing load — the question was per-request behavior, not the
wall. Full answer texts were saved for offline quality analysis:

| temp | unique answers / 1,500 | unique brands per question | median length | cost / 1,500 | p50 |
|---|---|---|---|---|---|
| 0.0 | **74 (5%)** | 4.9 | 606 chars | $3.42 | 6.0s |
| 0.5 | 1,500 (100%) | 6.3 | 638 | $3.31 | 5.8s |
| 1.5 | 1,500 (100%) | 7.1 | 687 | $3.72 | 6.7s |
| 2.0 | 1,498 (100%) | 7.2 | 715 | $3.94 | 7.2s |

(temp 1.0 from earlier runs: ~950 output tokens, p50 ~7.6–8.2s, ~$0.0025/answer.) Three
findings. Cost and latency climb mildly with temperature (+15% at 2.0 vs 0.0, via longer
answers) — real but not dramatic. Diversity is where the action is: at temp 0, 150 asks of
the same question collapse to ~7 distinct answers (and even that isn't perfectly
deterministic — GPU batching nondeterminism), while temp ≥ 0.5 yields 100% unique answers;
the diversity gain flattens after ~1.0 while cost keeps climbing, so there's no reason to
exceed 1.0. Quality held everywhere: brand-mention rate ~100% even at 2.0, and the *head*
of the brand distribution (Roborock, iRobot/Roomba, Shark) is identical at every
temperature — temperature changes the tail variety, which is exactly what brand analytics
cares about. *Drove:* temp 1.0 as the sampling recommendation, and the "temp-0 hides the
distribution" argument with numbers attached. *parallelism() implied:* n/a — temperature
moves cost and latency slightly (±15%) but doesn't change the sustainable rate.

## Findings

### 1. The SDK defaults are the first production incident waiting to happen

Ramp v1 (stock SDK config): latency exploded from 6.6s (10 rps) to **242s p50** (100 rps)
with near-zero errors. Root cause chain, all confirmed in SDK source:

- google-genai's async path uses a plain `httpx.AsyncClient` — [**default pool of 100
  connections**](https://www.python-httpx.org/advanced/resource-limits/). Little's law: 100
  connections ÷ ~8s latency ≈ **12 rps per client**, and
  the observed drain time at 100 rps (453s) matched pool-queueing math almost exactly.
- The SDK **retries 429s internally by default** (~5 attempts, tenacity backoff). Errors
  are absorbed silently; the signal moves into latency.
- `asyncio.wait_for` timeouts proved **advisory** against the retry layer (4,509 requests
  ran past the 120s "timeout" and returned success). HTTP-layer timeouts actually bind;
  asyncio cancellation does not.

Fix: construct the client with an explicit pool and an httpx-level timeout.
After the fix (ramp v2): **latency flat from 10 to 50 rps**
(p50 6.7–7.1s) — identical load that previously showed p50 110s.

**How the pool relates to `parallelism()`, and why 2–2.5×.** `parallelism()` is the
advertised concurrency contract — how many questions one instance should have in
flight — and the caller's semaphore is meant to be the limit that actually binds. The
pool just needs to stay out of the way: when it binds first, the queueing is invisible
(that's what looked like "API collapse" in v1), while semaphore queueing is obvious.
The experiments bracket the ratio from both sides: a pool *below* in-flight demand was
the v1 failure itself (100 connections vs. ~160 implied in-flight at 20 rps); a pool
*equal to* it leaves no headroom for retry/keep-alive transients or callers overshooting
the advertised value; and the 2,500-connection pools in these runs never came into
play — clean runs self-regulated to ~400 in-flight via Little's law. That lands the
ratio at ~2–2.5×: enough to absorb transient demand, sized so the semaphore, not the
pool, is always the limit you hit first. The provider derives its pool from
`parallelism()` (2.5×) rather than exposing a separate knob, so the invariant
(pool > in-flight) holds automatically.

### 2. Regional vs Global: Vertex's PayGo rate behavior is dynamic, contention-based, and endpoint-dependent

- **429s occur even at 1 rps** (7 across 1,080 baseline requests, randomly distributed).
  On [Standard PayGo](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo),
  a 429 means transient shared-capacity contention, [not a quota hit](
  https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deploy/error-code-429) —
  consistent with Google's docs.
- **Regional (`us-central1`)**: clean at 50 rps in one run (0.03% errors, sustained
  ~2.9M TPM — *above* the Tier-1 baseline, so minute-scale bursting is real), then **25%
  errors at the same 50 rps** in a later run. Two candidate explanations, not yet
  separated: time-varying shared capacity, and "acceleration limits" (v2 ramped gradually
  10→20→50; the failing run cold-started at 50). Either way: **no fixed rps is dependable
  on a regional endpoint.**
- **Global endpoint**: 75 rps at 0.11% errors, 100 rps at 1.85% errors where regional
  showed 10%. Google's "use global for a larger capacity pool" advice is validated by our
  own data.

Questions: (1) Do residency requirements necessitate using the regional endpoint, or is the
global endpoint acceptable? (2) Is it possible that the region affects the answer output (my hypothesis is no)?

### 3. candidate_count is a strict win for sampling workloads

`candidate_count=N` is fully supported on Gemini 2.5 Flash (exactly 5.0 candidates per
successful request, 39k answers collected):

| Request rate | Answers/sec | Errors | p50 latency | $/1k answers |
|---|---|---|---|---|
| 10 rps | 50 | 0% | 8.2s | $2.33 |
| 20 rps | 100 | 0% | 8.2s | $2.35 |
| 50 rps | 250 | **0%** | 8.3s | $2.34 |
| 75 rps | 375 | 6.4% (stop) | 22.6s* | $2.36 |

*client-contaminated (loop lag 33s).

- **Latency is flat in candidate count**: 5 candidates (~4,700 output tokens) take the same
  ~8.2s as 1 candidate (~950 tokens). Generation is concurrent server-side.
- **250 answers/sec clean** vs. the ~100 answers/sec wall for single-candidate traffic —
  the contention wall is substantially **request-denominated**, not purely token-denominated
  (our TPM-only hypothesis was wrong; 14.7M TPM sustained here vs. ~5.8M TPM failing
  single-candidate).
- **~8% cheaper per answer** (input tokens amortize across candidates).

Blocker: `LLM.SimpleResponse.answer: str` carries one answer. Multi-candidate support is an
interface decision (see open questions).

### 4. Temperature: diversity, cost, and the temp-0 trap

25 rps × 60s per point, global endpoint, full answers saved for analysis:

| temp | unique answers / 1500 | unique brands per question | median len | cost/1500 | p50 |
|---|---|---|---|---|---|
| 0.0 | **74 (5%)** | 4.9 | 606 chars | $3.42 | 6.0s |
| 0.5 | 1500 (100%) | 6.3 | 638 | $3.31 | 5.8s |
| 1.5 | 1500 (100%) | 7.1 | 687 | $3.72 | 6.7s |
| 2.0 | 1498 (100%) | 7.2 | 715 | $3.94 | 7.2s |

- **temp 0 collapses answer diversity** (~7 distinct answers per question) — fatal for
  distribution sampling. Also note: not 1 distinct answer per question — even temp 0 isn't
  perfectly reproducible at scale (GPU batching nondeterminism).
- **Diversity gains flatten after ~1.0** while cost keeps climbing (~+15% at 2.0 vs 0.0,
  via longer answers). Temp 1.0 is the sweet spot.
- **Coherence held even at 2.0** (brand-mention rate ~100%, answers still structured).
  Gemini 2.5 Flash reshuffles recommendations at high temp rather than degrading into noise.
- The **head of the brand distribution is temperature-insensitive** (Roborock, iRobot/Roomba,
  Shark dominate at every temp); temperature changes tail variety — exactly what brand
  analytics cares about.

## Decisions and tradeoffs

- **Standard PayGo assumed as the consumption mode.** Vertex offers several consumption
  modes that would materially change implementation logic: [Standard PayGo](
  https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo)
  (per-token, shared capacity — what we tested), [Priority PayGo](
  https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#gemini-models-2.5)
  (1.8× price for priority queueing), [Provisioned Throughput](
  https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/provisioned-throughput)
  (reserved capacity with an SLA — 429 semantics change: under purchased capacity,
  throttling surfaces as 5XX instead), and Batch/Flex inference (50% discount,
  latency-tolerant). Rate-limit behavior, error handling, retry semantics, and cost math
  all differ across these modes — the retry-and-backoff design here is correct for
  Standard PayGo specifically, and a mode switch should trigger a deliberate review of
  those assumptions rather than being treated as a pure config change.
- **google-genai over vertexai SDK**: first-class async client, per-request config, clean
  usage metadata. Cost: the httpx pool discovery (above) — the vertexai SDK's transport
  would have had different defaults.
- **SDK internal retries left ON**: they implement Google's own backoff guidance and are
  production-realistic. Tradeoff: our error counts underreport raw 429s; we treated the
  latency curve as the throttling signal instead.
- **Open-loop over closed-loop load**: closed-loop (fixed concurrency) hides overload by
  slowing arrivals; we needed the wall, not comfort.
- **Single-candidate provider interface kept**: `SimpleResponse` is the codebase contract;
  the candidates experiment used a separate probe rather than smuggling a list into the
  interface.
- **`parallelism()` defaults to 300, set from measurement**: ramp v2 sustained 50 clean
  rps at ~7–8s latency ≈ 400 in-flight per instance (Little's law), and 300 keeps margin
  under PayGo's time-varying capacity. The global endpoint argues for higher — it
  absorbed 75 rps with zero 429s, implying ~600 — but that run's client was already
  saturating (event-loop lag ~50s), so 600 is extrapolated rather than demonstrated, and
  a single default must also be safe for regional-pinned traffic. `GEMINI_PARALLELISM`
  overrides the value, and the connection pool derives from it at 2.5× (Finding 1).
  Revisit after soak tests on production-like hardware.
- **`global` endpoint as the default location**: the provider defaults
  `GOOGLE_CLOUD_LOCATION` to `global` on our own data, not just Google's advice — global
  absorbed 75 rps with zero 429s and 100 rps at 1.85% errors where `us-central1` showed
  10% at 100 rps and 25% at 50 rps in a later run (Finding 2). Tradeoff: pinning a
  region is now a deliberate override, so if data-residency rules apply to any traffic,
  that traffic must opt out of the default explicitly (open question 6).
- **No soak test, no >100 rps single-instance**: deferred — needs horizontal scale-out to
  measure cleanly (see next steps).

## Open questions for the team

1. **What is `ask_generic_question` actually for — realtime ad-hoc answers, or sampling
   answers to brand-related questions?** Half of this write-up's findings hang on the
   answer. If it's realtime Q&A, there is no case for candidate_count (5× output tokens
   for answers you'd discard) and the online rate-limit picture is the binding
   constraint. If it's sampling, three follow-ups become real work: the interface
   changes (multi-answer responses, finish-reason propagation — questions 3 and 4), the
   Batch/Flex evaluation (a flat 50% discount for latency-tolerant workloads, which
   batch sampling squarely is), and a candidate_count sweep — only n=1 and n=5 were
   tested, so where the latency and throughput curves bend between and beyond those
   points is unmeasured.
2. **Why does `together.py` pass `logprobs=1`?** `SimpleResponse` drops logprobs, so it's
   currently dead data. If confidence scoring is wanted downstream, Gemini supports it
   (`response_logprobs=True, logprobs=k`) but the interface must carry it.
3. **Should the interface support multiple answers per call?** The candidates data says yes
   for sampling workloads: same latency, cheaper, higher throughput.
4. **SimpleResponse drops finish-reason/safety metadata** — truncated or blocked answers are
   indistinguishable from short ones downstream, which can skew brand-mention stats.
5. **Cost reporting granularity**: do we want thinking tokens broken out vs. folded into
   output? (I folded them in to match the interface.)
6. **Is regional pinning (`us-central1`) a hard requirement** (data residency?) or
   historical? Global endpoint measurably absorbs more load, and the provider now defaults
   to `global` on that evidence — but if residency rules apply, that default must be
   reverted for affected traffic.

## Next steps before production

- **Scale the harness horizontally** (multiple processes/machines, or k6 in GCP) for clean
  >75 rps measurement; add per-step event-loop-lag and in-flight-count recording.
- **Resolve the cold-start question**: gradual-ramp vs. cold-start A/B at 50 rps regional
  (same time of day) to confirm/deny acceleration limits; if real, production deploys need
  traffic warm-up ramps.
- **Soak test at sustained 40–50 rps** (10+ min) on both endpoints.
- **Replication**: rerun key experiments at different times of day before quoting the
  numbers as stable.
- **Test `thinking_budget=0`** for cost; validate extraction quality on saved answers.
- **Evaluate the Batch/Flex tier**: at [$0.15 in / $1.25 out per 1M tokens](
  https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#gemini-models-2.5)
  it's a flat 50% discount for latency-tolerant workloads — which batch brand analytics
  squarely is. Likely a bigger cost lever than thinking-off, and it also sidesteps the
  online rate-limit picture entirely.
- **Interface work** if the team wants it: multi-answer responses, finish-reason propagation,
  optional logprobs.

## Sources

- [Standard PayGo (usage tiers, TPM baselines, 429 guidance)](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo)
- [Error code 429 (quota frameworks, retry strategy, acceleration limits)](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deploy/error-code-429)
- [Vertex AI Generative AI quotas and system limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/quotas)
- [Agent Platform pricing (Gemini 2.5 models)](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#gemini-models-2.5)
- [Gemini 2.5 Flash model documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/2-5-flash)
- [Provisioned Throughput](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/provisioned-throughput)
- [google-genai Python SDK](https://github.com/googleapis/python-genai) (v2.17.0; retry defaults and async transport confirmed in source)
- [httpx resource limits](https://www.python-httpx.org/advanced/resource-limits/) (default connection pool sizing)
- `gemini-api-dev` agent skill (local: `~/.agents/skills/gemini-api-dev/SKILL.md`) — used to validate SDK/model choices against current Gemini API best practices; indexes [ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs/llms.txt)

## AI usage disclosure

AI agents were used throughout this work: **Kimi K3 CLI** (interactive coding agent — provider
implementation, harness development, experiment execution, analysis, and drafting of this
document) and **Antigravity IDE with Gemini 3.6 Flash (High)** (editor assistance). All
experimental design decisions were reviewed and approved by the author, and all numbers in
this document come from the raw run data in `results/`.
