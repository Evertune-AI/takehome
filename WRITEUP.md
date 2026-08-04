# Gemini 2.5 Flash on Vertex — findings

**Status:** in progress. Experiments are being run; §5 is where the results will land.

Companion documents: [DESIGN.md](DESIGN.md) for the reasoning behind the
architecture, [RUNNING.md](RUNNING.md) for how to operate the harness.

---

## 1. Why I built a harness rather than a script

I had not worked on this kind of workload before — high-concurrency,
IO-dominated traffic against a metered third-party API — so the first thing I
did was not write code. I spent two to three hours reading and thinking: what
actually goes wrong when you scale IO-heavy traffic, what the plausible
designs are, and what each of them would and would not be able to tell me.

That research changed the shape of what I built, because it surfaced
bottlenecks I would not have thought to look for:

- **Client-side connection pool limits.** The number of requests you can have
  in flight is capped by your HTTP client long before the vendor has an
  opinion. A pool smaller than your configured concurrency silently queues the
  excess, and the ceiling you measure is your own.
- **File-descriptor and ephemeral-port exhaustion.** Every in-flight request
  holds a socket. Run out, and the failures look *exactly* like the vendor
  refusing you — same connection errors, no way to tell them apart after the
  fact unless you were watching the count at the time.
- **Server-side rate restriction.** Vertex can push back, and how it does so —
  what status, whether it tells you how long to wait, whether it is a
  per-project limit or a shared pool — determines whether backoff can be
  informed or has to be blind.

None of those show up if you write a loop that fires N requests and reports the
average. Worse, that loop would produce a number that *looks* authoritative
while measuring the wrong thing. The distinction I kept coming back to is:
**a capacity number is only as trustworthy as your ability to say whose limit
you hit.** That single requirement is what justified building a harness rather
than a script, and it drove most of the design.

So I picked a model and implemented it with three priorities:

1. **Flexible and easy to run**, so I could do many experiments cheaply rather
   than one careful one. Understanding comes from varying things and watching
   what moves.
2. **Instrumented well enough to attribute a slowdown**, not merely detect it.
   Time spent queued, time spent held by my own admission control, time spent
   waiting on Vertex, and time spent writing results are all recorded
   separately, because the remedy for each is different.
3. **Easy to configure**, so an experiment is one file rather than a
   remembered set of flags. A workload carries its own configuration, which
   means a run is reproducible from a single artefact.

The harness was worth the effort within the first day. Several of the things I
now know about this model — that reasoning tokens dominate billed output, that
truncation arrives as HTTP 200, that there is no per-project quota at all —
came out of the instrumentation rather than out of the requests.

---

## 2. Open questions, and what I assumed instead

I did this work over a weekend, so I could not ask. Everything below is a
question I would have sent by email, paired with the assumption I made in its
place. Each assumption is expressed as a configuration value rather than
hard-coded, so correcting one is an edit rather than a change.

**If this were my actual job I would have clarified these first, and only
assumed where a stakeholder genuinely could not answer.** Guessing at
requirements is not a virtue. That said, the harness is deliberately built so
that most of these questions can be *answered by experiment* rather than
argued about — which is a good position to be in regardless, because it means
a requirements conversation can start from measurements instead of intuitions.

### Traffic shape

| Question I would have asked | What I assumed |
|---|---|
| What is the real request volume and cadence — requests/day, burst shape, one nightly batch or continuous arrival? | Batch-oriented: scheduled refreshes and queued report generation, latency budget in minutes rather than seconds. |
| Is "hundreds of requests/second" *sustained*, or peak within a burst window? | Treated as sustained, which is the harder reading. A nightly batch that must clear in two hours has very different economics, and stating the requirement as a completion deadline would convert directly into a rate. |
| Is there an interactive path with a tighter latency SLO? | No — everything is batch. This is why the load driver is closed-loop (workers pulling from a queue) rather than open-loop: for a batch workload the saturating driver *is* the production model. |
| What is the real mix of request profiles — short rankings versus long-form reports? | Predominantly short brand-ranking prompts. Profiles are configurable per workload so a different mix is a config change. |

### Scale and capacity

| Question I would have asked | What I assumed |
|---|---|
| How much aggregate capacity can we obtain, and by which route? | Initially assumed a per-project token ceiling. **This turned out to be wrong and I was able to check it** — see §4. Gemini 2.5 Flash serves from dynamic shared quota with no per-project reservation, so the question becomes whether Provisioned Throughput is warranted, which is commercial rather than technical. |
| How many brands × categories × prompt variants per refresh, and how often? | Unknown, so nothing in the design depends on it. The work list is an input, not a fixed shape. |
| Is throughput shared across customers, with fairness requirements? | Single-tenant per run. Cross-customer fairness handled upstream. |

### Data and correctness

| Question I would have asked | What I assumed |
|---|---|
| What is the retention requirement for raw responses, and are there confidentiality constraints on storing them? | Full response text must be retained, since mention counting and sentiment need it. Volume is non-trivial, which is part of why responses and performance data are now written to separate streams — you can keep one without the other. |
| Is a clipped (truncated) response ever acceptable to analysis, or must it be discarded and reissued? | Always discard. A truncated brand ranking returning three of five brands is *worse* than an outright failure, because it flows into analysis as valid data and skews mention counts in a direction nothing downstream can detect. |
| Does analysis need reproducible responses across runs, or is statistical aggregation over varied output acceptable? | Aggregation is acceptable. `temperature=0` is the default so reruns are comparable, but nothing asserts equality. |
| Is multi-vendor comparison a near-term requirement? | Assumed yes-ish: the provider layer is split so that vendor-neutral concepts (fault taxonomy, dispositions, retry) live apart from Gemini specifics, and a test enforces that the shared layer imports no vendor SDK. |

### Where the assumptions are recorded

All twelve are in [DESIGN.md §2](DESIGN.md) with their basis and the config key
that controls each. Three have since been settled by measurement rather than
by asking, and are marked as such — including one that was simply withdrawn as
false.

---

## 3. How the harness works

One process. N worker coroutines pulling from a shared queue. Each worker
takes an item, asks admission control for permission, issues the request,
settles the permit against what was actually billed, and writes a record —
whether or not the request succeeded.

```
                    workloads/<name>.json
              ┌──────────────────────────────────┐
              │  config  │  defaults  │ requests │   one file = one experiment
              └────┬─────────────────────┬───────┘
                   │                     │
                   ▼                     ▼
        ┌────────────────────┐    ┌──────────────┐
        │ RunConfig          │    │  WorkItem[]  │
        │ validated, typed   │    └──────┬───────┘
        └────────┬───────────┘           │
                 │                       ▼
                 │                 ┌───────────┐
                 │                 │  Queue    │
                 │                 └─────┬─────┘
                 │        ┌──────────────┼──────────────┐
                 │        ▼              ▼              ▼
                 │   ┌─────────┐   ┌─────────┐    ┌─────────┐
                 │   │worker-0 │   │worker-1 │ …  │worker-N │   coroutines
                 │   └────┬────┘   └────┬────┘    └────┬────┘
                 │        └─────────────┼──────────────┘
                 │                      ▼
                 │        ┌───────────────────────────┐
                 └───────►│  FlowRegulator            │  may this go out?
                          │  token budget + permits   │  → gate_delay_ms
                          └─────────────┬─────────────┘
                                        ▼
                          ┌───────────────────────────┐
                          │  Gemini provider          │  retry, classification
                          │  pinned transport + pool  │  → upstream_ms
                          └─────────────┬─────────────┘
                                        ▼
                          ┌───────────────────────────┐
                          │  GenerationResult         │  disposition, tokens,
                          │  12 dispositions          │  timings
                          └─────────────┬─────────────┘
                                        ▼
                          ┌───────────────────────────┐
                          │  RunLedger (queued, async)│
                          └──────┬─────────────┬──────┘
                                 ▼             ▼
                    observations-0.jsonl   responses-0.jsonl

     ┌─────────────────────┐                    ┌──────────────────┐
     │ HostTelemetry       │───────────────────►│  telemetry.csv   │
     │ own thread, 1s tick │  CPU, RSS, fds,    └──────────────────┘
     │ never starved by    │  disk IO, loop lag,
     │ a busy event loop   │  req/s, tokens/s
     └─────────────────────┘

                      results/<name>/  ──►  scripts/analyze.py  ──►  tables + PNGs
```

### The parts, and why each exists

**Provider** — wraps the Gemini SDK. Pins the async transport and sizes its
connection pool from config, then *asserts* both at startup, because an
unnoticed pool cap turns a client-side ceiling into a vendor-side conclusion.
Resolves credentials before the run starts rather than inside the first
request. Maps SDK errors onto a vendor-neutral fault taxonomy, and — the part
that matters most — resolves every response to one of twelve **dispositions**,
because this model returns HTTP 200 for refusals, recitation blocks and
truncation alike.

**Regulator** — admission control. A token-per-minute budget with a
concurrency bound, both enforced. It is a spend and blast-radius control
rather than a mirror of a vendor quota, since there is no vendor quota to
mirror. It learns each profile's real output size from a rolling p95, because
what it is actually projecting is *reasoning*, which cannot be predicted from
the answer length you asked for.

**Executor** — the single path every request takes. Same code in production
and under load; only the work source and the reporting differ. Records queue
time, gate time, upstream time, decode time and write time **separately**, so
a slowdown can be attributed rather than merely observed.

**Ledger** — two append-only JSONL streams per worker: performance data and
answer text, split because the text is over half the bytes and a throughput
test does not read it. Either can be switched off. Resume reads the
performance stream and skips work whose outcome could not change on a reissue.

**Telemetry** — samples on its own thread, not the event loop. That is a
correctness decision: a coroutine sampler is starved by exactly the condition
it exists to measure, and produced one sample where a healthy run produced
eight. Writes its CSV from that thread too, so the series costs the request
path nothing.

**Analysis** — `scripts/analyze.py` regenerates every reported number from
committed raw data with one command, and draws the figures.

---

## 4. What can be tuned

Everything below lives in a workload's `config` block. CLI flags override it,
so a sweep varies one dimension without editing the experiment file.

### Where requests go, and where results land

| Knob | Tunes |
|---|---|
| `provider.project` | GCP project. Falls back to `$GOOGLE_CLOUD_PROJECT`. |
| `provider.location` | Region. More than a routing detail: under dynamic shared quota each region is a separate pool, so this is the one lever that changes how much capacity is available rather than how much of it we use. |
| `provider.model` | Model id. Recorded per request, so a workload states what it ran against. |
| `run_dir` | Root for results; each workload gets a subfolder under it. |

### Concurrency — three bounds, the smallest wins

| Knob | Tunes | Notes |
|---|---|---|
| `workers` | How many coroutines pull from the queue | ~1 KB each. Cheap; raise freely. If this is the smallest bound, the symptom is queue time. |
| `regulator.max_concurrent` | How many permits are outstanding | Your admission policy. If smallest, the symptom is gate time. |
| `provider.max_concurrent` | Connection pool size | The real physical resource — one socket per in-flight request. Validation refuses a regulator bound larger than this. |

`--concurrency N` sets the last two together; `--workers N` sets the first.
Effective concurrency is the minimum of all three.

### Rate and cost

| Knob | Tunes |
|---|---|
| `regulator.token_budget_per_min` | Output tokens per minute the run may spend. The primary throttle, denominated in tokens because cost and latency scale with output length while request count does not. |
| `regulator.burst_seconds` | How much budget may accumulate while idle. Larger means a burstier opening. |
| `profiles.<name>.projected_output_tokens` | Seed estimate per request; refined toward the observed p95 as evidence arrives. |

### Request shaping, per profile

| Knob | Tunes |
|---|---|
| `thinking_budget` | Reasoning allowance. `0` disables it; `null` or `-1` lets the model choose. |
| `max_output_tokens` | Sets the output cap directly. **Required when thinking is unbounded**, since the cap is otherwise derived from the thinking budget and shrinks exactly as reasoning becomes free to grow. The driver warns if you leave it unset in that combination. |
| `projected_output_tokens`, `output_margin_tokens` | Feed the derived cap: `projected + thinking + margin`. |
| `min_expected_chars` | Below this, a `STOP` counts as truncated rather than complete. |
| `temperature` | Sampling. `0` by default so reruns are comparable. |

### Reliability

| Knob | Tunes |
|---|---|
| `retry.max_attempts` | Attempt cap. Only retryable faults are retried at all. |
| `retry.deadline_s` | Wall-clock budget per request, whichever trips first. |
| `retry.base_delay_s`, `retry.max_delay_s` | Full-jitter backoff bounds. `Retry-After` overrides when present. |
| `provider.timeout_s` | Per-request timeout. |
| `provider.max_keepalive` | Keepalive slots. Fewer than the concurrency bound forces TLS renegotiation, which reads as vendor slowness. |

### Recording

| Knob | Tunes |
|---|---|
| `ledger.observations` | Write performance records. **Off disables resume.** |
| `ledger.responses` | Write answer text. Off keeps every metric at roughly half the IO. |
| `ledger.queue_size`, `ledger.batch_max` | Write-path shape — queue depth before backpressure, records per write. |
| `resume` | Skip work already recorded with an outcome that could not change. |
| `--telemetry-interval` | Sampling cadence, default 1s. |
| `--persist all\|observations\|none` | Shorthand for the two ledger switches. |
| `--deadline-s` | Stop the whole run after N seconds. |
| `--limit N` | Use only the first N requests. |

---

## 5. Experiments

*To be filled in.*
