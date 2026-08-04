# Gemini 2.5 Flash on Vertex — findings

**Status:** two fourteen-level sweeps and one sustained soak, 88,400 requests. Headline in §4.3, the persistence A/B in §4.4, and the soak in §4.5 — which revises some of what came before it.

Companion document: [MoreDetails.md](MoreDetails.md) — the harness that produced these numbers, every knob it exposes, and how to run it.

---

## 1. Context

This system was different than anything I've ever worked on before - the type of work being done had minimal processing and was mostly I/O heavy work. In the interest of being able to play around with this and learn more for myself, I decided to create a test harness that would allow me to easily run experiments and analyze results to get practical experience and insight interfacing with a generative LLM API.

### 1.1 What I did

I first started by spending 2-3 hours researching the problem space and getting an understanding of this type of workload and what bottlenecks might exist. I also spent time thinking about what I wanted to design, both with respect to the production system and the testing framework used to evaluate it. I then evaluated design options and mapped out what I wanted to learn by using the test framework / harness.

I then used Agentic coding tools (namely Claude Opus 5) to map out a solid design doc and slowly implement the test test framework / harness I envisioned while providing guidance at every step of the way. I then configured and ran experiments with the test framework, collected data and ran some minor analysis that would help inform decisions for production if this was a real assignment.

When desigining the harness that would handle "production workloads", I prioritized scale and efficiency to keep costs under control. When designing the testing framework I prioritized flexibility, ease of use /configurability and detailed data collection and telemetry which doesn't affect performance of the production system itself.

While I might have gone overboard with the harness and testing system, I feel like it was well worth the effort for the learning experience. This is especially true when considering that this testing framework reveled things that wouldn't have been clear otherwise. Things like things the fact that reasoning tokens dominate billed output, that truncation arrives as HTTP 200 and that there is seemingly no per-project GCP request quota at all.

---

## 2. Questions + Assumptions

Most of the work done was over the weekend when getting an answer to clarifying questions probably would have been difficult. As a result, I put the questions I had paired with the assumption I made in their place in [MoreDetails.md §1](MoreDetails.md#1-questions-and-assumptions) so this document stays on the findings. Each assumption is expressed as a configuration value rather than hard-coded, so correcting one is an edit rather than a change.

If this were my actual job I would have clarified these first and only assumed where a stakeholder genuinely couldn't answer, since guessing at requirements isn't something I'd want to make a habit of. That being said the harness is deliberately built so that most of these questions can be *answered by experiment* rather than theorization, which is a good position to be in regardless because it means a requirements conversation can start from measurements instead of intuitions.

---

## 3. The harness

The harness is a single process running N worker coroutines that all pull from the same queue. The part that matters most is that the same code path handles both production work and load tests, and only the work source and the reporting change between the two. I built it that way because a load test running against a separate implementation is really only measuring that separate implementation, so any ceiling it found wouldn't tell me much about what actually ships.

Beyond the obvious counters it records where each request's time actually went, split into queued, gated, upstream, decoding and writing, along with what the host was doing while that was happening. It also resolves every response into one of twelve dispositions instead of just reading the status code, which turned out to matter more than I expected because this model returns HTTP 200 for refusals, recitation blocks and truncation alike.

Everything else is in [MoreDetails.md](MoreDetails.md): the fifteen ceilings a request can run into and the counter that exposes each one, the architecture and why each component exists, the full list of knobs, and how to actually run an experiment and read the output. Nothing in §4 depends on having read it first.

---

## 4. Experiments

### 4.0 My Machine

The experiments were run on my personal computer, the specs are detailed below to provide a reference point for the data collected in these experiments.

| | |
|---|---|
| CPU | Intel Core i7-13700K — **16 physical / 24 logical cores**, 3.4 GHz base |
| Memory | 31.8 GB |
| OS | Windows 11 Education, build 26200 |
| Storage | Samsung 970 EVO Plus NVMe SSD |
| Network | 1 Gbps ethernet (2.5GbE adapter, negotiated at 1 Gbps) |
| Ephemeral ports | 16,384 (49152–65535) — the ceiling on simultaneous outbound sockets |
| Runtime | CPython 3.14.6, single process |

The core count is worth calling out up front, because it ends up being the thing that limits everything else. The sweep saturated at 104-120% CPU, which is one core, while the other 23 sat idle. That's the GIL: only one thread executes Python bytecode at a time, so a 24 core machine gives a single process client exactly one core's worth of capacity. Everything in §4.2 about hitting the client's own ceiling should be read as hitting 1/24th of this machine.

Networking never came close to being a constraint. Peak observed output was around 43k tokens/s, which at roughly 4 bytes per token works out to about 1.4 Mbit/s against a 1 Gbps link.

### 4.1 Concurrency sweep

This was fourteen levels and 29,200 requests on a single process, identical in every respect except concurrency. I removed the harness limits for it (token budget effectively infinite, `workers = permits = pool = level`), turned retries off so that any vendor pushback would show up rather than being quietly absorbed, set no output cap so nothing would truncate, and disabled reasoning so the requests stay short and concurrency is what's actually being tested.

Everything below can be regenerated with:

```bash
python scripts/compare.py results/sweep_c* --charts
```

| level | reqs | dur_s | req/s | p50 | p95 | p99 | p95/base | cpu% | lag_ms | rss | 429s | state |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 86.2 | 0.58 | 1561 | 3426 | 3954 | 1.0× | 6 | 0 | 122 | 0 | ok |
| 10 | 100 | 19.4 | 5.16 | 1611 | 3719 | 4162 | 1.1× | 8 | 1 | 125 | 0 | ok |
| 25 | 150 | 17.5 | 8.57 | 1570 | 3737 | 6138 | 1.1× | 14 | 0 | 128 | 0 | ok |
| 50 | 250 | 15.1 | 16.52 | 1565 | 3635 | 9050 | 1.1× | 23 | 0 | 132 | 0 | ok |
| 100 | 400 | 14.3 | 27.98 | 1539 | 3639 | 8338 | 1.1× | 30 | 1 | 142 | 0 | ok |
| **250** | 750 | 14.2 | **52.92** | **1607** | 3645 | 7491 | 1.1× | 59 | 7 | 169 | 0 | **ok — last healthy** |
| 500 | 1000 | 22.0 | 45.52 | 6374 | 13311 | 14943 | 3.9× | **104** | **1375** | 219 | 0 | degraded |
| 750 | 1500 | 28.0 | 53.63 | 11716 | 21629 | 25035 | 6.3× | 104 | 2998 | 289 | 0 | degraded |
| 1000 | 2000 | 58.0 | 34.46 | 14783 | 34886 | 38233 | 10.2× | 116 | 2765 | 290 | 0 | degraded |
| 2000 | 3000 | 62.6 | 47.90 | 23890 | 53907 | 56538 | 15.7× | 108 | 2748 | 364 | 0 | degraded |
| 3000 | 3500 | 72.4 | 48.31 | 35492 | 59464 | 64042 | 17.4× | 120 | 2295 | 368 | **3** | degraded |
| 4000 | 4500 | 120.4 | 37.36 | 58555 | 104174 | 110374 | 30.4× | 107 | 3157 | 328 | **7** | degraded |
| 5000 | 5500 | 109.0 | 50.47 | 52725 | 92876 | 96832 | 27.1× | 113 | 2111 | 411 | **1** | degraded |
| 6000 | 6500 | 137.7 | 47.20 | 69064 | 124866 | 130403 | 36.5× | 114 | 2603 | 435 | **10** | degraded |

Whether a level counts as degraded is a fixed predicate rather than my judgement: completion below 99%, p95 above 2× the concurrency-1 baseline, or throttling above 1%. It gets applied by `classify_levels()` in `scripts/compare.py` so every level in the table was judged by the same rule, and only the latency clause ever tripped.

There is a limitation in the high levels that the per-run charts made obvious but that the summary table hides. Each level only issues slightly more requests than its concurrency, so the top levels never reach a steady state, they just absorb one burst and then drain:

| level | requests | rounds | seconds at ≥90% saturation | of total | what it measures |
|---|---|---|---|---|---|
| 250 | 750 | 3.0 | 4.0 | 29% | mostly steady |
| 1000 | 2000 | 2.0 | 24.1 | 41% | steady |
| 2000 | 3000 | 1.5 | 26.0 | 42% | steady |
| 4000 | 4500 | 1.1 | 25.1 | 21% | **burst + drain** |
| 6000 | 6500 | 1.1 | 21.1 | 15% | **burst + drain** |

At 6,000 the in-flight count reaches 6,000 within about four seconds and then decays monotonically for the remaining 130, because there's nothing left in the queue to refill it. So what the reported throughput describes at those levels is 6,500 requests being absorbed and drained in 137s rather than a sustained rate, and the latency figures are inflated by requests that spent most of their life sitting behind a CPU-bound event loop.

I don't think this weakens the headline, if anything it strengthens it. Concurrency 250 had a genuine steady state and was healthy while in it, and the levels that weren't healthy were never really being asked to sustain anything in the first place. Fixing it properly would mean many more requests per level, or the open-loop arrival-rate driver I deferred.

![sweep overview](results/basic_no_persistence/sweep/sweep_overview.png)

### 4.2 Things I found

**The client's own ceiling arrives first.** Not a single 429 appeared below concurrency 3,000, which is nine levels and 9,200 requests without the vendor objecting once, and by then the core had been pinned since 500.

**Vertex does eventually push back, but gently.** The first three `429 RESOURCE_EXHAUSTED` showed up at concurrency 3,000, then 7 at 4,000, 1 at 5,000 and 10 at 6,000. That's twenty-one out of 29,200 requests, or 0.07%, an order of magnitude below the 1% that would count as degradation, and it isn't monotonic in concurrency, which looks more like a shared pool with varying contention than a fixed per-tenant limit. So on the evidence of the sweep alone this looked like the edge of Vertex's tolerance rather than its limit, and I only got there by driving the client 36× past its healthy point on one core. That reading did not survive the soak in §4.5, where the same concurrency held for fifteen minutes produced a throttle rate more than ten times higher. The message itself is bare:

> `429 RESOURCE_EXHAUSTED — Resource exhausted. Please try again later.`

**No `Retry-After` header, and no numeric guidance in the body.** That settles a question I'd left open, since it means backoff here has to be blind, which is what the retry policy already assumed. The field was being captured on the fault and then dropped before the record was written, so I've fixed that and a future run can answer this from data rather than from me reading error messages by hand.

**The limit is one CPU core.** CPU tracks concurrency almost linearly up to 250 (59%), then pins at 104-116% from 500 upward and stays there. 104% of one core is the GIL ceiling for a single Python process, and a second core can't help with Python bytecode, so there's nothing left to tune past it.

**Event loop lag is the signal that says it's the client rather than Vertex.** Below concurrency 250 it never exceeds 7ms, but at 500 it's 1,375ms and by 750 it's 2,998ms, so the process spent whole seconds at a time not servicing requests. Every latency figure at those levels includes the client's own scheduling delay.

**Past concurrency 250, more concurrency only buys latency.** Throughput rises cleanly to 52.9 req/s and then goes 45.5, 53.6, 34.5, 47.9, which is noise around a flat line, while p50 goes from a flat 1,570ms to 6,374, 11,716, 14,783 and 23,890ms. At the top level a median request takes 15× the baseline for no additional work.

**The fastest level isn't the one I'd run**, which is why maximum throughput is the wrong thing to select on. Concurrency 750 was nominally fastest at 53.6 req/s against 250's 52.9, but paid p50 11,716ms versus 1,607ms for it, which is seven times the latency for 1.3% more throughput.

**Almost nothing failed.** 29,158 of 29,200 requests completed, or 99.86%, and the failures were twenty-one throttles and twenty-one `link_fault`s, all at concurrency 1,000 or above. The link faults are `ReadError` and `RemoteProtocolError: Server disconnected without sending a response`, so the far end was closing connections, which at these levels is about as likely to be load-shedding as anything on the client side. What I found notable is that there was no descriptor or port exhaustion despite 6,000 simultaneous sockets against a 16,384-port range, since that was the nearest untested ceiling and still wasn't the one that bound.

![sweep outcomes](results/basic_no_persistence/sweep/sweep_outcomes.png)

**Memory isn't a constraint yet**, though it does grow steadily: 122MB at concurrency 1, 169MB at 250, 364MB at 2,000 and 435MB at 6,000. That's roughly 52KB per in-flight request at the top end, so even 20,000 concurrent would fit comfortably in this machine's 32GB.

**Throughput at high concurrency isn't steady, it's a sawtooth.** This is the thing I didn't expect, and the summary table hides it completely since an average of 47 req/s reads as a system doing 47 req/s.

![c6000 time series](results/basic_no_persistence/sweep_c6000/charts/timeseries.png)

Completed requests per second swings between near zero and 160 rather than settling anywhere, and event loop lag sawtooths between about 2ms and 2.6s with a peak every ten seconds or so, while process CPU sits flat at 100% the whole time. In-flight decays smoothly, so that part is the burst-and-drain problem from §4.1 rather than the oscillation. My guess was that responses arrive in waves faster than one core can decode them, and the soak in §4.5 confirms it isn't just draining: the sawtooth is still there with the queue held full.

**There are more charts than I've used here.** Every level has its own folder under `results/sweep_c*/charts/` with a six-panel time series, latency and token distributions, a composition breakdown and a per-template comparison, and all of it regenerates from the committed raw data with `python scripts/analyze.py results/<run> --charts`. The soak has its own set under `results/soak/sweep_30000/charts/`. I've pulled out the figures that make the argument, but there's a good deal more in there worth a look.

### 4.3 The number

> **~53 requests/second sustained, at concurrency 250, on one process using one of this machine's 24 cores, with p50 latency unchanged from the single-request baseline.**

Everything above that concurrency is a worse deal on every axis. It's worth being clear that this is a statement about the client rather than about Vertex, since the first vendor refusal only appeared at 3,000 concurrent, twelve times higher, and even there at 0.06%. Since one process uses one of 24 cores, the arithmetic worth testing is whether N processes reach N × 53 req/s. I originally wrote that nothing in the sweep suggested Vertex would be what stops that, and the soak in §4.5 has since shown that was a consequence of runs too short to provoke it, so the multi-process question now has to be asked against a vendor that does push back.

There are three caveats. The first is that it was taken with reasoning disabled and I never established whether that matches production. Gemini 2.5 Flash has thinking on by default so it's what you get unless you turn it off, but the brief says nothing about it and I didn't test whether a brand-ranking answer is any better for having it. It matters either way, since reasoning costs 3.4× the latency and 4.6× the tokens on this profile.

The second is that it's one sample at one time of day, and under dynamic shared quota regional contention varies, so this is better treated as a reading than as a constant.

The third is duration, and it turned out to be the one that mattered. The whole campaign was 29,200 requests, which at the few hundred requests/second I assumed for production is about 97 seconds of traffic, and the top levels are worse than that average suggests since concurrency 6,000 issued 6,500 requests and spent 15% of its run saturated. §4.5 is the run I did about it, and it moved the numbers enough that I'd treat everything in this section as a burst measurement rather than a sustained one.

### 4.4 Does persisting the answers cost anything?

I re-ran the whole sweep with the response stream switched on, so that's fourteen levels again and 29,200 more requests, identical in every other respect. There's a test asserting the two workload sets differ in exactly one config field, so anything that shows up between them is attributable. They live in `workloads/basic_no_persistence/` and `workloads/basic_with_persistence/`, with `results/` mirroring that structure so the two campaigns can't accidentally resume into each other.

![persistence A/B](results/sweep_ab/sweep_ab.png)

**In the healthy range persistence is free.** Through concurrency 250 the two throughput curves are indistinguishable, 52.92 against 51.89 req/s at the knee which is a 2% difference, and `writing_ms` came out as 0.00% of request-seconds at every single level of both sweeps, including the level that wrote 12MB.

**The control is what makes that believable.** At concurrency 1 the client is doing essentially nothing, with no loop lag, 5% CPU and one request at a time, and yet upstream p50 is 9% higher in the second campaign. That's the vendor moving between runs rather than anything I changed, and it gives me a yardstick. The bottom-left panel plots each level's ratio against that 1.09× drift line, and through the healthy range it sits right on it at 1.07-1.15, so persistence isn't contributing anything above the noise floor.

**Above concurrency 250 the comparison stops being informative.** The ratio scatters between 1.00 and 1.64 with no trend, and one level is actually faster with persistence on. Both regimes are CPU-saturated and neither reaches a steady state, so the differences are larger than any systematic effect could be and smaller than the run-to-run variance.

**What I'd do differently.** Running all of A and then all of B confounds the variable with time of day, and the 9% drift proves that isn't negligible under dynamic shared quota. It should have interleaved instead, A then B at each level, so drift hits both arms equally. That's a scheduling change to the driver loop rather than a redesign.

**The practical upshot is to keep the answers.** My earlier decision to disable them for load testing was defensible when I made it but it isn't supported by the measurement: they cost 51-54% more bytes and nothing detectable in time, and turning them off means you can't check whether answer quality degraded under load.

---

### 4.5 The soak: 30,000 requests at concurrency 6,000

The duration caveat above bothered me enough that I ran one more experiment. It's the same level 6,000 workload with 30,000 requests instead of 6,500, so the queue holds about five rounds of work rather than one, and answer text is persisted. Everything else is identical to the sweep level, which means anything that differs is down to duration.

It worked in the sense that in-flight sat flat at 6,000 for 750 of the 927 seconds, or 81% of the run against 15% for the burst version. This is the first run that measured a sustained rate rather than a queue draining.

![soak time series](results/soak/sweep_30000/charts/timeseries.png)

**The sawtooth is structural, not an artefact of draining.** This was the main thing I wanted to settle and the answer is clear enough. With the queue full for 81% of the run, throughput still swings between roughly 5 and 100 req/s and loop lag still sawtooths between about 10ms and 2s continuously through the whole flat section. So it isn't burst absorption, it's something in how the client handles responses, and item 5 of §4.6 is now a real investigation rather than a hunch.

**Vertex pushes back much harder when the draw is sustained.** This is the finding that changes the most:

| run | reqs | dur_s | req/s | complete | 429s | 429% | link_fault |
|---|---|---|---|---|---|---|---|
| burst, no persistence | 6,500 | 138 | 47.20 | 99.8% | 10 | 0.15% | 6 |
| burst, with persistence | 6,500 | 185 | 35.13 | 99.6% | 4 | 0.06% | 22 |
| **soak, with persistence** | **30,000** | **927** | **32.37** | **96.8%** | **538** | **1.79%** | **435** |

Same concurrency, same prompts, same everything except how long it ran for, and the throttle rate went up by somewhere between 12 and 30 times. That puts it past the 1% threshold I'd been using for degradation, and completion fell to 96.8%, which is the first time any run has failed the completion clause rather than the latency one.

**It still isn't a fixed ceiling though.** Bucketing the throttles by when each request finished:

| window (s) | done | 429s | 429% |
|---|---|---|---|
| 0-150 | 5,256 | 228 | 4.34 |
| 150-300 | 5,279 | 139 | 2.63 |
| 300-450 | 4,028 | 24 | 0.60 |
| 450-600 | 4,259 | 15 | 0.35 |
| 600-750 | 5,444 | 118 | 2.17 |
| 750-900 | 5,081 | 14 | 0.28 |

If I'd exhausted some allowance the rate would climb and stay there. Instead it starts high, falls away, spikes again around 600s and then drops to almost nothing, which is what regional contention varying underneath me looks like rather than a per-tenant limit. So the shared pool reading from §4.2 survives, it's just that a sustained draw runs into that contention far more often than a short burst does.

![soak composition](results/soak/sweep_30000/charts/breakdown.png)

**Throughput went down rather than up.** 32.37 req/s against 47.20 for the burst at the same concurrency. Some of that is the 3.2% of requests that failed, but most of it is that the burst figure was flattered by measuring a queue draining rather than a system running.

**Most of the latency here isn't Vertex.** p50 came out at 102 seconds, which sounds alarming until you notice that 64.4% of request-seconds was time queued for a worker. With 30,000 requests and 6,000 workers most requests wait several rounds before they're even issued, which is what a closed-loop driver does when you hand it more work than workers. The vendor-facing figure is upstream time, and even that is inflated by loop lag peaking at 11 seconds.

**Writing still costs nothing measurable.** `writing` was 0.0% of request-seconds across 54MB written, which is the claim from the A/B I most wanted to test over minutes rather than seconds. It held.

**One thing I can't explain.** Open descriptors peaked at 2,439 while in-flight reached 6,000. That contradicts one connection per in-flight request, so either connections are being reused more than I assumed or Windows handle counting isn't measuring what I think it is. Worth checking, since the port exhaustion reasoning in §4.2 leans on it.

The run cost 5,314,521 billed output tokens, or roughly $13 at list rates.

---

### 4.6 What I would do next

Split into the ones that would change the conclusion and the ones that would just tidy it up.

#### The big ones

1. **Run two processes.** The cheapest test of the whole conclusion. One process pins a core at concurrency 500 while Vertex still isn't complaining, so if two get near double the rate then the ceiling is ours and scaling out is the answer. The architecture is already shaped for it, since `lane_id` is on every record, the ledger writes one file per lane, and resume and analysis both glob across lanes. What's missing is a coordinator to spawn the processes, split the work list and divide the budget.

2. **Find the real knee, at higher resolution.** The sweep jumps from 250 to 500, so 250 isn't a measured knee, it's just the highest level I happened to test that stayed healthy. Stepping through 250, 260, 270 and so on would find where throughput actually stops rising. Then I'd check whether that per-process figure survives multiple processes: if it does then capacity planning is multiplication, and if it doesn't then there's a shared resource I haven't found.

3. **Size the process count for 60-70% machine CPU.** A run uses one core out of 24, which is about 4% of the machine. 60-70% leaves headroom for bursts without wasting the box, and that's roughly 15 to 17 processes if one process really does pin one core. Telemetry samples `psutil.Process(os.getpid())` so `cpu_percent` is process-only, which means holding a machine-level target needs system-wide CPU recorded alongside it.

4. **Settle whether production wants reasoning on.** Everything here was measured with it off, and I don't actually know that production wants it on, since Gemini 2.5 Flash just enables thinking by default and the brief says nothing either way. Running the same prompt set twice and comparing on answer quality would settle it. Worth doing early because reasoning was 76-81% of billed output: if quality is the same then production runs it off and these numbers stand, and if it isn't then the rate drops by roughly the 3.4× latency cost and everything needs redoing.

5. **Work out what causes the sawtooth, and whether smoothing it helps.** The soak settled that this is structural rather than an artefact of the queue draining (§4.5), so it's worth chasing. A smooth 50 req/s and a bursty average of 50 req/s are not the same system to plan against. Two config findings point at a likely cause: `h2` isn't installed, so httpx runs HTTP/1.1 and opens one connection per concurrent request, and `keepalive_expiry` is still httpx's 5 second default, so any stall longer than five seconds expires a wave of idle connections that then re-handshake together. Half an hour with `py-spy` on a concurrency-500 run would confirm it. I've already ruled out the obvious candidate, since response deserialisation costs 0.018ms each, which is 54,000 responses per second on one core. If it is connection churn then `pip install h2` and a longer expiry might raise the ceiling for an afternoon's work.

6. **Find where Vertex's refusal rate actually settles.** The soak changed this from "push harder until something gives" into a narrower question. A sustained draw at concurrency 6,000 refuses 1.79% of requests, but in bursts that move between 4.3% and 0.28% over the run rather than converging, so I don't have a number I'd plan against. I'd want several soaks at different concurrencies and different times of day to see whether there's a rate that holds, and to find out whether backing off on a 429 actually recovers throughput or just moves the contention around.

#### The nitpicks

7. **Repeat at several times of day.** Under dynamic shared quota a ceiling measured once is a sample, and everything here came from one window. The 9% drift between the two persistence campaigns is evidence that the window matters.

8. **Interleave A/B arms instead of running each end to end.** That same 9% drift is larger than most effects worth testing, and alternating at each level costs nothing.

9. **Report the saturated-window rate rather than the whole-run average.** `throughput_rps` divides by total duration including ramp and drain, which dilutes roughly 109 req/s down to the 52.9 I reported at concurrency 250. A few lines in `compare.py`, though it only means much once item 6 is done.

10. **Stop writing every request out by hand.** A workload file currently lists each request individually, which is fine at 750 of them and silly at 30,000: `workloads/soak/sweep_30000.json` is 11.5MB holding 16 distinct questions repeated 1,875 times each, and `workloads/` as a whole is 35MB of mostly duplicated JSON. The file should be able to say "these 16 prompts, 30,000 times" or "generate N from this template" and expand at load time, with the literal list kept as an option for when the exact request set matters. It would make the repo smaller, make a sweep definition readable, and stop me from regenerating megabytes every time I want to change a level.
