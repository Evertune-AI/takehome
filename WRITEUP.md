# Gemini 2.5 Flash on Vertex — findings

**Status:** two fourteen-level sweeps complete, 58,400 requests. Headline in
§4.3, the persistence A/B in §4.4.

Companion document: [MoreDetails.md](MoreDetails.md) — the harness that
produced these numbers, every knob it exposes, and how to run it.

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

The core count is worth calling out up front, because it ends up being the thing that limits everything else. The sweep saturated at 104-120% CPU, which is one core, while the other 23 sat idle. That's the GIL: only one thread executes Python bytecode at a time, so a 24 core machine gives a single process client exactly one core's worth of capacity. Everything in §4.2 about hitting our own ceiling should be read as hitting 1/24th of this machine.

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

**The harness' own ceiling arrives first.** Not a single 429 appeared below concurrency 3,000, which is nine levels and 9,200 requests without the vendor objecting even once, and by then our own core had already been pinned since 500.

**Vertex does eventually push back, but gently.** The first three `429 RESOURCE_EXHAUSTED` of the campaign showed up at concurrency 3,000, then 7 at 4,000, 1 at 5,000 and 10 at 6,000. That's twenty-one in total out of 29,200 requests, or 0.07%, which is an order of magnitude below the 1% threshold that would count as degradation. It also isn't monotonic in concurrency, which is more what you'd expect from a shared pool with varying contention than from a fixed per-tenant limit. The message itself is bare:

> `429 RESOURCE_EXHAUSTED — Resource exhausted. Please try again later.`

**There was no `Retry-After` header and no numeric guidance in the body.** That settles a question I'd left open, which is that backoff here can't use server guidance and has to be blind, and that's what the retry policy already assumed anyway. The field was being captured on the fault and then dropped before the record was written, so I've fixed that, and a future run can answer this from data rather than from me reading error messages by hand.

So the honest summary is that we found the edge of Vertex's tolerance rather than its limit. 0.07% refusals at 6,000 concurrent is a vendor starting to lean on us, not one telling us to stop, and the only way we got there at all was by driving our own client 36× past its healthy point on a single core.

**Our limit is one CPU core.** CPU tracks concurrency almost linearly up to 250 (59%), then pins at 104-116% from 500 upward and just stays there. 104% of one core is the GIL ceiling for a single Python process, and since a second core can't help with Python bytecode this is a wall rather than a milestone.

**Event loop lag is what gives it away.** Below concurrency 250 it never exceeds 7ms, but at 500 it's 1,375ms and by 750 it's 2,998ms, meaning the process spent whole seconds at a time not servicing requests. Every latency figure at those levels therefore includes our own scheduling delay, so none of them are measurements of Vertex.

**Throughput plateaus at around 53 req/s.** It rises cleanly to 52.9 at concurrency 250 and then goes 45.5, 53.6, 34.5, 47.9, which is noise around a flat line. Past 250, more concurrency only buys latency.

**Latency past that point gets bad quickly.** p50 is flat at roughly 1,570ms through concurrency 250, then 6,374, 11,716, 14,783 and 23,890ms. At the top level a median request takes 15× the baseline for no additional work.

**The fastest level isn't the one you'd want to run**, which is why maximum throughput is the wrong thing to select on. Concurrency 750 was nominally the fastest at 53.6 req/s against 250's 52.9, but it paid p50 11,716ms versus 1,607ms to get there. That's seven times the latency for 1.3% more throughput, so the last healthy level is the number I'd actually quote.

**Almost nothing failed.** 29,158 of 29,200 requests completed, which is 99.86%, and the failures were twenty-one throttles and twenty-one `link_fault`s, all of them at concurrency 1,000 or above. The link faults are `ReadError` and `RemoteProtocolError: Server disconnected without sending a response`, so the far end was closing connections, which at these levels is about as likely to be load-shedding as anything on our side. What I found notable is that there was no descriptor or port exhaustion at all despite 6,000 simultaneous sockets against a 16,384-port range, since that was the nearest untested client ceiling and it still wasn't the one that bound.

![sweep outcomes](results/basic_no_persistence/sweep/sweep_outcomes.png)

**Memory isn't a constraint yet**, though it does grow steadily: 122MB at concurrency 1, 169MB at 250, 364MB at 2,000 and 435MB at 6,000. That works out to roughly 52KB per in-flight request at the top end, so even 20,000 concurrent would fit comfortably in this machine's 32GB, which means memory won't be what stops a single process.

**Throughput at high concurrency isn't steady, it's a sawtooth.** This is the thing I didn't expect and the summary table completely hides, since an average of 47 req/s sounds like a system doing 47 req/s. The c6000 time series shows what's actually happening:

![c6000 time series](results/basic_no_persistence/sweep_c6000/charts/timeseries.png)

Completed requests per second swings between near zero and 160 rather than settling anywhere, and event loop lag sawtooths between about 2ms and 2.6s with a peak every ten seconds or so. Process CPU meanwhile sits flat at 100% for the entire run, so the core is busy the whole time even during the troughs. In-flight decays smoothly, which is the burst-and-drain problem from §4.1 rather than anything to do with the oscillation. My guess is that responses arrive in waves faster than one core can decode them, and item 5 of §4.5 is about confirming that and finding out whether smoothing it changes the ceiling.

**There are more charts than I've used here.** Every level has its own folder under `results/sweep_c*/charts/` with a six-panel time series, latency and token distributions, a composition breakdown and a per-template comparison, and all of it regenerates from the committed raw data with `python scripts/analyze.py results/<run> --charts`. I've pulled out the figures that make the argument, but there's a good deal more in there worth looking at than I've put in this document.

### 4.3 The number

> **~53 requests/second sustained, at concurrency 250, on one process using
> one of this machine's 24 cores, with p50 latency unchanged from the
> single-request baseline.**

Everything above that concurrency is a worse deal on every axis. It's also worth being clear that this is a statement about our client rather than about Vertex, since the first vendor refusal only appeared at 3,000 concurrent, which is twelve times higher, and even there it was 0.06%. Given that one process only uses one of 24 cores, the arithmetic actually worth testing is whether N processes reach N × 53 req/s, and nothing in the sweep gives me a reason to expect Vertex to be what stops that before somewhere north of 3,000 concurrent.

There are three caveats on the number itself. The first is that it was taken with reasoning disabled, and I never established whether that matches production or not. Gemini 2.5 Flash has thinking on by default so it's what you get unless you turn it off, but nothing in the brief says whether this workload wants it, and I didn't test whether a brand-ranking answer is any better for having it. It matters either way, because reasoning costs 3.4× the latency and 4.6× the tokens on this profile, so if production does want it on then the request rate drops considerably for the same token throughput. The second caveat is that it's one sample at one time of day, and under dynamic shared quota regional contention varies, so this is better treated as a reading than as a constant.

The third is about duration, and it's the one I'd want to fix first. The entire campaign was 29,200 requests, which at the few hundred requests/second I assumed for production works out to roughly 97 seconds of traffic. The top levels are worse than that average suggests, since concurrency 6,000 only issued 6,500 requests and spent 15% of the run at saturation. So what this number describes is behaviour over seconds rather than over hours, and nothing here ran long enough to surface the things that only appear with time: connection pool churn, memory creep, or contention in the shared quota pool shifting under sustained draw.

### 4.4 Does persisting the answers cost anything?

I re-ran the whole sweep with the response stream switched on, so that's fourteen levels again and 29,200 more requests, identical in every other respect. There's a test asserting that the two workload sets differ in exactly one config field, which means anything that shows up between them is attributable.

The two live in `workloads/basic_no_persistence/` and `workloads/basic_with_persistence/`, with `results/` mirroring that structure so the two campaigns can't accidentally resume into each other.

![persistence A/B](results/sweep_ab/sweep_ab.png)

**In the healthy range persistence is free.** Through concurrency 250 the two throughput curves are indistinguishable, 52.92 against 51.89 req/s at the knee which is a 2% difference, and `writing_ms` came out as 0.00% of request-seconds at every single level of both sweeps, including the level that wrote 12MB.

**The control is what makes that believable.** At concurrency 1 the client is doing essentially nothing, with no loop lag, 5% CPU and one request at a time, and yet upstream p50 is 9% higher in the second campaign. That's the vendor moving between runs rather than anything I changed, and it gives me a yardstick to measure against. The bottom-left panel plots each level's ratio against that 1.09× drift line, and through the healthy range the ratio sits right on it at 1.07-1.15, so persistence isn't contributing anything above the noise floor.

**Above concurrency 250 the comparison stops being informative.** The ratio scatters between 1.00 and 1.64 with no trend at all, and one level is actually faster with persistence turned on. Both regimes are CPU-saturated and neither reaches a steady state, so the differences are larger than any systematic effect could be and smaller than the run-to-run variance, which means nothing can really be concluded there.

**What I'd do differently.** Running all of A and then all of B confounds the variable with time of day, and the 9% drift proves that isn't negligible under dynamic shared quota. The experiment should have interleaved instead, A then B then A then B at each level, so that drift affects both arms equally. That's a scheduling change to the driver loop rather than a redesign, and it's probably the single cheapest improvement to make to how this harness runs experiments.

**The practical upshot is to keep the answers.** My earlier decision to disable them for load testing was defensible when I made it but it isn't supported by the measurement: they cost 51-54% more bytes and nothing detectable in time, and turning them off means you can't check whether answer quality degraded under load.

---

### 4.5 What I would do next

Split into the ones that would change the conclusion and the ones that would
just tidy it up.

#### The big ones

1. **Run two processes.** The cheapest test of the whole conclusion. One
   process pins a core at concurrency 500 while Vertex still isn't
   complaining, so if two get near double the rate then the ceiling is ours
   and scaling out is the answer. The architecture is already shaped for it,
   since `lane_id` is on every record, the ledger writes one file per lane,
   and resume and analysis both glob across lanes. What's missing is a
   coordinator to spawn the processes, split the work list and divide the
   budget.

2. **Find the real knee, at higher resolution.** The sweep jumps from 250 to
   500, so 250 isn't a measured knee, it's just the highest level I happened
   to test that stayed healthy. Stepping through 250, 260, 270 and so on would
   find where throughput actually stops rising. Then I'd check whether that
   per-process figure survives multiple processes: if it does then capacity
   planning is multiplication, and if it doesn't then there's a shared
   resource I haven't found.

3. **Size the process count for 60-70% machine CPU.** A run uses one core out
   of 24, which is about 4% of the machine. 60-70% leaves headroom for bursts
   without wasting the box, and that's roughly 15 to 17 processes if one
   process really does pin one core. Telemetry samples
   `psutil.Process(os.getpid())` so `cpu_percent` is process-only, which means
   holding a machine-level target needs system-wide CPU recorded alongside it.

4. **Settle whether production wants reasoning on.** Everything here was
   measured with it off, and I don't actually know that production wants it
   on, since Gemini 2.5 Flash just enables thinking by default and the brief
   says nothing either way. Running the same prompt set twice and comparing on
   answer quality would settle it. Worth doing early because reasoning was
   76-81% of billed output: if quality is the same then production runs it off
   and these numbers stand, and if it isn't then the rate drops by roughly the
   3.4× latency cost and everything needs redoing.

5. **Work out what causes the sawtooth, and whether smoothing it helps.**
   Throughput oscillates rather than settling (§4.2), and a smooth 50 req/s
   and a bursty average of 50 req/s are not the same system to plan against.
   Two config findings point at a likely cause: `h2` isn't installed, so httpx
   runs HTTP/1.1 and opens one connection per concurrent request, and
   `keepalive_expiry` is still httpx's 5 second default, so any stall longer
   than five seconds expires a wave of idle connections that then re-handshake
   together. Half an hour with `py-spy` on a concurrency-500 run would confirm
   it. I've already ruled out the obvious candidate, since response
   deserialisation costs 0.018ms each, which is 54,000 responses per second on
   one core. If it is connection churn then `pip install h2` and a longer
   expiry might raise the ceiling for an afternoon's work.

6. **Push the load 2-3× if Vertex still isn't the limit.** By this point I'd
   know my real client capacity, and if Vertex is still refusing only 0.07%
   then the next step is to push much harder and find where it genuinely says
   stop. This also fixes the steady-state problem, since the top levels issue
   barely more requests than their concurrency: c6000 issued 6,500 and spent
   15% of the run saturated. I'd want roughly 10× concurrency per level, or
   the arrival-rate driver I deferred.

#### The nitpicks

7. **Repeat at several times of day.** Under dynamic shared quota a ceiling
   measured once is a sample, and everything here came from one window. The 9%
   drift between the two persistence campaigns is evidence that the window
   matters.

8. **Interleave A/B arms instead of running each end to end.** That same 9%
   drift is larger than most effects worth testing, and alternating at each
   level costs nothing.

9. **Report the saturated-window rate rather than the whole-run average.**
   `throughput_rps` divides by total duration including ramp and drain, which
   dilutes roughly 109 req/s down to the 52.9 I reported at concurrency 250.
   A few lines in `compare.py`, though it only means much once item 6 is done.
