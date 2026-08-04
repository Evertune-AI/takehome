# Gemini 2.5 Flash on Vertex — findings

**Status:** two fourteen-level sweeps complete, 58,400 requests. Headline in
§7.3, the persistence A/B in §7.4; the harness that produced them is §3–§6.

Companion document: [RUNNING.md](RUNNING.md) for how to operate the harness.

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
| How much aggregate capacity can we obtain, and by which route? | Initially assumed a per-project token ceiling. **This turned out to be wrong and I was able to check it** — see §3, row 13. Gemini 2.5 Flash serves from dynamic shared quota with no per-project reservation, so the question becomes whether Provisioned Throughput is warranted, which is commercial rather than technical. |
| How many brands × categories × prompt variants per refresh, and how often? | Unknown, so nothing in the design depends on it. The work list is an input, not a fixed shape. |
| Is throughput shared across customers, with fairness requirements? | Single-tenant per run. Cross-customer fairness handled upstream. |

### Data and correctness

| Question I would have asked | What I assumed |
|---|---|
| What is the retention requirement for raw responses, and are there confidentiality constraints on storing them? | Full response text must be retained, since mention counting and sentiment need it. Volume is non-trivial, which is part of why responses and performance data are now written to separate streams — you can keep one without the other. |
| Is a clipped (truncated) response ever acceptable to analysis, or must it be discarded and reissued? | Always discard. A truncated brand ranking returning three of five brands is *worse* than an outright failure, because it flows into analysis as valid data and skews mention counts in a direction nothing downstream can detect. |
| Does analysis need reproducible responses across runs, or is statistical aggregation over varied output acceptable? | Aggregation is acceptable. `temperature=0` is the default so reruns are comparable, but nothing asserts equality. |
| Is multi-vendor comparison a near-term requirement? | Assumed yes-ish: the provider layer is split so that vendor-neutral concepts (fault taxonomy, dispositions, retry) live apart from Gemini specifics, and a test enforces that the shared layer imports no vendor SDK. |

### Where the assumptions live

None of them is a constant in the code. Each is a configuration value; §5 names
the key that controls it, and every run's `run.json` records the values that run
actually used, so a result can always be traced back to the assumptions behind
it. Three of the questions above have since been settled by measurement rather
than by asking — including one whose assumed answer turned out to be simply
false (§3, row 13).

---

## 3. Every ceiling between a request and an answer

A request has to pass through all of these, and **the lowest one wins**. The
point of the table is that most of them are ours, not the vendor's — and
several are invisible unless you were watching the right counter at the time.

Rows are ordered roughly by how early they bite.

| # | Ceiling | Whose | Typical size | How it shows up | Where to see it |
|---|---|---|---|---|---|
| 1 | **Worker coroutines** | ours, configured | ~1 KB each; thousands are free | Requests sit in the queue while workers are busy | `queued_for_worker` share, `in_flight` plateaus below the pool |
| 2 | **Admission permits** | ours, configured | whatever `regulator.max_concurrent` says | Requests wait before being issued at all | `gated_by_budget` share, `gate_delay_ms` |
| 3 | **Token budget** | ours, configured | `token_budget_per_min` | Paced admission even with permits free | `gate_delay_ms` rising while `in_flight` is below the cap |
| 4 | **HTTP connection pool** | ours, configured | one socket per in-flight request | Requests block acquiring a connection; concurrency plateaus at the pool size | `assert_transport_pinned` at startup; `in_flight` flat at exactly the pool number |
| 5 | **File descriptors / handles** | OS | POSIX default 1024, raisable; Windows uses handles with no comparable cap | Connection errors **indistinguishable from vendor rejection** | `open_descriptors` in `telemetry.csv`; `verify_descriptor_headroom` warns at startup |
| 6 | **Ephemeral ports** | OS | ~28k on Linux, ~16k on Windows, held for ~60s each by `TIME_WAIT` | Connection failures under high churn, *after* a run has been going a while | `open_descriptors` climbing; keepalive reuse is the mitigation |
| 7 | **CPU** — TLS handshakes, JSON decode | ours | one core, and the GIL means one core is the budget for Python work | Everything slows at once; the loop stops servicing promptly | `cpu_percent` and **`loop_lag_ms`** in `telemetry.csv` |
| 8 | **Event loop** | ours | single-threaded, cooperative | Any blocking call freezes every in-flight request | `loop_lag_ms` — the single best "it's us" signal |
| 9 | **Memory** | ours | response buffers, queued records, held answers | Slowdown then failure | `rss_mb` |
| 10 | **Disk IO** | ours | ledger writes | Backpressure on the write queue, then on requests | `disk_write_kb_s`, `writing` share, ledger `bytes` |
| 11 | **Network bandwidth** | shared | responses are ~2 KB; input is tiny | Rising `upstream_ms` with no server-side cause | `upstream_ms` vs token counts — bandwidth is implausible until very high rates |
| 12 | **DNS resolution** | shared | cached after the first lookup | A stall at the very start of a run only | Preflight probe timing |
| 13 | **Per-project vendor quota** | Vertex | **none for this model** — measured, see §2 | Would be 429s at a fixed rate | `throttle_signals`; enumerated via `gcloud alpha services quota list` |
| 14 | **Dynamic shared quota pool** | Vertex | regional, shared across tenants, no published figure and possibly no stable value | 429 / `RESOURCE_EXHAUSTED`, varying with time of day | `throttle_signals`, `disposition = throttled` |
| 15 | **Model latency floor** | Vertex | ~5s measured with reasoning on, ~2s with it off | No amount of concurrency reduces it; it sets the in-flight count needed for a given rate | `upstream_ms` p50 |

Three things worth drawing out:

- **Ceilings 1–4 are all ours and all configured.** If a run plateaus there,
  the number measured says nothing about Vertex. That is the failure this
  harness is built to make impossible to commit by accident.
- **Ceilings 5 and 6 are the dangerous ones**, because they produce connection
  errors that look exactly like the vendor refusing us. The only defence is
  having watched the descriptor count while it happened, which is why it is a
  column in the telemetry series rather than a summary statistic.
- **Ceiling 15 is why concurrency is unavoidable.** By Little's law, in-flight
  requests = rate × latency. At a 5s latency floor, 100 requests/second needs
  500 in flight — which walks straight back up into ceilings 4, 5 and 6.

---

## 4. How the harness works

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

## 5. What can be tuned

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

## 6. Using the harness

Two directories carry the whole workflow:

```
workloads/<name>.json   ──run──►   results/<name>/
   the experiment                    what happened
```

**An experiment is a file in `workloads/`.** It holds its own configuration
*and* its requests, so it fully describes a run — hand it to someone else and
they reproduce exactly what you did, with no second file and no remembered
flags.

**Results land in `results/<name>/`**, where `<name>` is the workload's `name`
field, defaulting to its filename. One folder per workload, reused across runs
so a rerun resumes rather than paying twice:

```
results/geo_sample/
  observations-0.jsonl   one line per request: outcome, timings, tokens
  responses-0.jsonl      one line per request: the answer text
  telemetry.csv          one row per second: CPU, RSS, descriptors, disk,
                         loop lag, req/s, tokens/s, in-flight
  run.json               config snapshot, environment, run report
  charts/                PNGs, once you ask for them
```

### The commands

```bash
# 1. See what a run would do and what it would cost. Issues nothing.
python pipeline_run.py --work workloads/geo_sample.json

# 2. Actually run it.
python pipeline_run.py --work workloads/geo_sample.json --confirm

# 3. Read the results.
python scripts/analyze.py results/geo_sample

# 4. Group by any field, and draw the figures.
python scripts/analyze.py results/geo_sample --by template_id --charts
```

**Dry run is the default** — nothing reaches Vertex without `--confirm`. The
dry run prints the resolved configuration, how many requests are pending after
resume, and an estimated token and dollar cost, which is the cheapest possible
place to notice a misconfigured experiment.

### Varying one thing without editing the file

CLI flags override the workload's config, so a sweep does not need seven
edited files if you would rather not have them:

```bash
for c in 10 50 100 250 500; do
  python pipeline_run.py --work workloads/geo_sample.json \
      --run "sweep-c$c" --workers $c --concurrency $c --confirm
done
```

`--run NAME` sends results to `results/NAME/` instead of the workload's own
folder, which keeps each level separate and comparable.

### Reading a result

The run prints a report when it finishes, and `analyze.py` reproduces it from
the files at any later point. The line to look at first is this one:

```
where request-seconds went
  waiting upstream    70.2%      ← Vertex
  queued for worker   26.7%      ← not enough workers
  gated by budget      3.1%      ← our own admission control
  writing              0.0%      ← the ledger
```

That is the whole diagnostic in one line: it says *which* ceiling you hit, and
therefore which knob to move next. Cross-check it against `loop_lag_ms` in the
telemetry — if that is high, the run was constrained by this machine and the
latency figures describe us rather than the vendor.

Full operating detail, including troubleshooting, is in
[RUNNING.md](RUNNING.md).

---

## 7. Experiments

### 7.0 The machine

Every number below is a property of this host as much as of Vertex, so it has
to be stated. The relationship is asymmetric: a faster client would move the
client-side ceilings and leave the vendor-side ones alone.

| | |
|---|---|
| CPU | Intel Core i7-13700K — **16 physical / 24 logical cores**, 3.4 GHz base |
| Memory | 31.8 GB |
| OS | Windows 11 Education, build 26200 |
| Storage | Samsung 970 EVO Plus NVMe SSD |
| Network | 1 Gbps ethernet (2.5GbE adapter, negotiated at 1 Gbps) |
| Ephemeral ports | 16,384 (49152–65535) — the ceiling on simultaneous outbound sockets |
| Runtime | CPython 3.14.6, single process |

**The core count is the headline, and it is not a good one.** The sweep
saturated at 104–120% CPU — *one core* — while **23 sat idle**. That is the
GIL: only one thread executes Python bytecode at a time, so a 24-core machine
gives a single-process client exactly one core's worth of capacity. Everything
in §7.2 about hitting our own ceiling should be read as hitting **1/24th of
this machine**.

Networking is not close to a constraint: peak observed output was ~43k
tokens/s, which at ~4 bytes per token is roughly 1.4 Mbit/s against a 1 Gbps
link.

### 7.1 Concurrency sweep

Fourteen levels, 29,200 requests, one process. Identical in every respect except
concurrency: harness limits removed (token budget effectively infinite,
`workers = permits = pool = level`), retries off so vendor pushback is visible
undisguised, no output cap so nothing truncates, reasoning disabled so requests
are short and *concurrency* is what is under test.

Regenerate everything below with:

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

Degradation is the §6.3 predicate, not a judgement: completion below 99%, p95
above 2× the concurrency-1 baseline, or throttling above 1%. Only the latency
clause ever tripped.

**A limitation of the high levels, which the per-run charts made obvious and
the summary table hides.** Each level issues only slightly more requests than
its concurrency, so the top levels never reach a steady state — they absorb one
burst and then drain:

| level | requests | rounds | seconds at ≥90% saturation | of total | what it measures |
|---|---|---|---|---|---|
| 250 | 750 | 3.0 | 4.0 | 29% | mostly steady |
| 1000 | 2000 | 2.0 | 24.1 | 41% | steady |
| 2000 | 3000 | 1.5 | 26.0 | 42% | steady |
| 4000 | 4500 | 1.1 | 25.1 | 21% | **burst + drain** |
| 6000 | 6500 | 1.1 | 21.1 | 15% | **burst + drain** |

At 6,000 the in-flight count reaches 6,000 within four seconds and then decays
monotonically for the remaining 130 — there is nothing left in the queue to
refill it. So the reported throughput at those levels is *"6,500 requests
absorbed and drained in 137s"*, not a sustained rate, and the latency figures
are inflated by requests that spent most of their life behind a CPU-bound
event loop.

This does not weaken the headline — it strengthens it. Concurrency 250 had a
genuine steady state and was healthy in it; the levels that were not healthy
were not even being asked to sustain anything. Fixing it properly means many
more requests per level, or the open-loop arrival-rate driver I deferred.

![sweep overview](results/sweep/sweep_overview.png)

### 7.2 What the sweep found

**Our ceiling arrives first, by a wide margin.** Not a single 429 appeared
below concurrency 3,000 — nine levels and 9,200 requests without the vendor
objecting once. Our own core was pinned from 500 upward.

**Vertex does eventually push back, and we found where.** The first three
`429 RESOURCE_EXHAUSTED` of the campaign appeared at concurrency 3,000, then 7
at 4,000, 1 at 5,000 and 10 at 6,000. **Twenty-one in total out of 29,200
requests — 0.07%**, an order of magnitude below the 1% threshold that would
count as degradation, and not monotonic in concurrency, which is what a shared
pool with varying contention looks like rather than a fixed per-tenant limit.
The message is bare:

> `429 RESOURCE_EXHAUSTED — Resource exhausted. Please try again later.`

**No `Retry-After` header, and no numeric guidance in the body.** That settles
a question I had left open: backoff here cannot use server guidance and
has to be blind, which is what the retry policy already assumed. (The field was
being captured on the fault and then dropped before the record; it is now
recorded, so a future run answers this from data rather than from reading
messages by hand.)

The honest summary is therefore: **we found the edge of Vertex's tolerance, not
its limit.** 0.07% refusals at 6,000 concurrent is a vendor beginning to lean,
not one saying stop — and we could only reach that by driving our own client
36× past its healthy point, on one core.

**That limit is one CPU core.** CPU tracks concurrency almost linearly to 250
(59%), then pins at 104–116% from 500 upward and stays there. 104% of one core
is the GIL ceiling for a single Python process: a second core cannot help with
Python bytecode, so this is a wall rather than a milestone.

**Event loop lag is the smoking gun.** Below 250 it never exceeds 7ms. At 500
it is 1,375ms and by 750 it is 2,998ms — the process spent whole seconds not
servicing requests. Every latency figure at those levels therefore includes
our own scheduling delay and is **not a measurement of Vertex**.

**Throughput plateaus at ~53 req/s.** It rises cleanly to 52.9 at concurrency
250, then goes 45.5 → 53.6 → 34.5 → 47.9 — noise around a flat line. Past 250,
more concurrency buys latency and nothing else.

**Latency past the knee is catastrophic.** p50 is flat at ~1,570ms through
concurrency 250, then 6,374 → 11,716 → 14,783 → 23,890ms. At the top level a
median request takes **15× the baseline**, for no additional work.

**The fastest level is not the one to run**, which is why max-throughput is the
wrong criterion. Concurrency 750 was nominally fastest at 53.6 req/s — against
250's 52.9 — but paid p50 11,716ms versus 1,607ms. Seven times the latency for
1.3% more throughput. The last *healthy* level is the number worth quoting.

**Practically nothing failed.** 29,158 of 29,200 requests completed —
**99.86%**. Twenty-one throttles and twenty-one `link_fault`s, all at
concurrency ≥1,000.
The link faults are `ReadError` and `RemoteProtocolError: Server disconnected
without sending a response` — the far end closing connections, which at these
levels is as likely load-shedding as anything local. Notably **no descriptor or
port exhaustion**, despite **6,000 simultaneous sockets** against a
16,384-port range — the nearest untested client ceiling, and still not the one
that bound.

![sweep outcomes](results/sweep/sweep_outcomes.png)

**Memory is not a constraint yet** but grows steadily: 122MB at concurrency 1,
169MB at 250, 364MB at 2,000, 435MB at 6,000. Roughly 52KB per in-flight
request at the top end, so even 20,000 concurrent would fit in this machine's
32GB — memory will not be what stops a single process.

**Per-level detail** is in `results/sweep_c*/charts/`: a six-panel time series,
latency and token distributions, a composition breakdown, and a per-template
comparison for each of the fourteen levels. The 6,000 series is the most
instructive — CPU flat at 100% for the whole run, and loop lag sawtoothing
between 1ms and 2.6s as batches of responses arrive faster than one core can
decode them.

### 7.3 The number

> **~53 requests/second sustained, at concurrency 250, on one process using
> one of this machine's 24 cores, with p50 latency unchanged from the
> single-request baseline.**

Everything above that concurrency is a worse deal on every axis. And this is a
statement about **our client**, not about Vertex: the first vendor refusal
appeared only at 3,000 concurrent, twelve times higher, and even there at
0.06%. Since one process uses one of 24 cores, the arithmetic worth testing is
whether N processes reach N × 53 req/s — and the sweep gives no reason to
expect Vertex to be what stops it before somewhere north of 3,000 concurrent.

Two caveats on the number itself. It was taken with **reasoning disabled**, so
it does not describe production: reasoning costs 3.4× the latency and 4.6× the
tokens, which would roughly cut the request rate for the same token throughput.
And it is **one sample at one time of day** — under dynamic shared quota,
regional contention varies, so this is a reading rather than a constant.

### 7.4 Does persisting the answers cost anything?

The whole sweep was re-run with the response stream switched on — fourteen
levels again, 29,200 more requests, identical in every other respect. A test
asserts the pair differs in exactly one config field, so anything that shows up
is attributable.

`workloads/basic_no_persistence/` and `workloads/basic_with_persistence/`, with
`results/` mirroring that structure so the two cannot resume into each other.

![persistence A/B](results/sweep_ab/sweep_ab.png)

**In the healthy range, persistence is free.** Through concurrency 250 the two
throughput curves are indistinguishable (52.92 vs 51.89 req/s at the knee, a 2%
difference), and `writing_ms` is **0.00% of request-seconds at every level of
both sweeps** — including the level that wrote 12MB.

**The control is what makes that believable.** At concurrency 1 the client is
doing essentially nothing: no loop lag, 5% CPU, one request at a time. Yet
upstream p50 is **9% higher** in the second campaign. That is the vendor
moving between runs, not anything we changed — and it sets the yardstick. The
bottom-left panel plots each level's ratio against that 1.09× drift line, and
through the healthy range the ratio sits *on* it (1.07–1.15). Persistence
contributes nothing above the noise floor.

**Above concurrency 250 the comparison stops being informative.** The ratio
scatters between 1.00 and 1.64 with no trend — one level is *faster* with
persistence on. Both regimes are CPU-saturated and neither reaches a steady
state, so the differences are larger than any systematic effect could be and
smaller than the run-to-run variance. Nothing can be concluded there.

**What I would do differently.** Running all of A and then all of B confounds
the variable with time of day, which the 9% drift proves is not negligible
under dynamic shared quota. The experiment should have interleaved — A, B, A,
B at each level — so drift affects both arms equally. That is a scheduling
change to the driver loop, not a redesign, and it is the single cheapest
improvement to make to how this harness runs experiments.

**Practical upshot:** keep the answers. The earlier decision to disable them
for load testing was defensible when made but is not supported by measurement:
they cost 51–54% more bytes and nothing detectable in time, and turning them
off means you cannot check whether answer quality degraded under load.

---

### 7.5 What I would do next

**Ordered by what I would actually do first, which is not the same as by
ambition.** The first item is cheap and might make the third unnecessary.

1. **Profile the core before spending anything on more of them.** Something
   consumes a full core at ~50 req/s, and I do not know what. I ruled out the
   obvious candidate by measurement: response deserialisation costs 0.018ms
   each — SDK model validation is 87% of that, raw JSON parsing the rest —
   which is 54,000 responses/second on one core, three orders of magnitude of
   headroom. So it is not parsing.

   The remaining suspects are all connection-related, and two configuration
   findings point the same way. **`h2` is not installed**, so httpx runs
   HTTP/1.1 and opens *one TCP connection per concurrent request* — 6,000
   sockets and 6,000 TLS handshakes at the top level, where HTTP/2 would
   multiplex them over a handful. And **`keepalive_expiry` is still httpx's
   5-second default**: I sized `max_keepalive_connections` from config but
   never touched the expiry, so any loop stall longer than five seconds
   expires a wave of idle connections that then re-handshake together. The
   observed ~7-second period in network bursts is consistent with that.

   Half an hour with `py-spy` or `cProfile` on a concurrency-500 run would
   settle it. Two possible outcomes, and both are worth knowing:

   - **If TLS and connection setup dominate**, then `pip install h2` plus a
     longer keepalive expiry may raise the single-core ceiling substantially,
     for an afternoon's work rather than a week's. It would invalidate every
     capacity number here — a different transport is a different experiment —
     so the sweep would need re-running, but that is cheap.
   - **If it is something else**, at least the multi-process work in (3) is
     being done for a measured reason rather than a plausible one.

   Building a process pool and then discovering a one-line config change would
   have done it is the specific mistake this step exists to avoid.

2. **Interleave A/B experiments rather than running each arm end to end.**
   The 9% vendor-side drift measured between the two persistence campaigns
   (§7.4) is larger than most effects worth testing, so running all of one arm
   then all of the other confounds the variable with time. Alternating at each
   level costs nothing and makes every future comparison sound.
3. **Report the saturated-window rate, not the whole-run average.** The
   headline understates itself: `throughput_rps` divides by total duration,
   which includes ramp-up and drain, and at concurrency 250 that dilutes ~109
   req/s down to the 52.9 reported — a factor of two. Little's law
   (250 ÷ 1.607s ≈ 156 req/s) and the observed 165.7 peak both corroborate the
   higher figure. This is a few lines in `compare.py`, and it should be done
   together with (5) rather than instead of it: a better statistic over a run
   that never sustained anything is still not a sustained rate.

4. **Multi-process.** I deferred this pending evidence; the evidence
   is now in. One process saturates a core at concurrency 500 while Vertex is
   still not complaining, so the question — can N processes reach N× the rate?
   — is both answerable and high value. The architecture is already shaped for
   it: `lane_id` is on every record, the ledger writes one file per lane, and
   both resume and analysis already glob across lanes. What is missing is a
   coordinator to spawn the processes, split the work list, divide the token
   budget, and aggregate progress. Worth doing *after* (1), not before.
5. **Repeat at several times of day.** Under DSQ a ceiling measured once is a
   sample. Every number here was taken within one window.
6. **Give each level enough requests to reach a steady state.** The top levels
   issued barely more requests than their concurrency, so they measured burst
   absorption rather than a sustained rate. 10× concurrency per level would
   fix it, at proportionate cost — or the arrival-rate driver, which imposes a
   rate rather than a queue depth.
7. **Push past 6,000 to find where Vertex actually says stop.** We found the
   edge of its tolerance (0.07% refusals, non-monotonic) but not its limit, and
   reaching even that required driving our own client 36× past healthy. Doing
   this properly needs (4) — more client capacity, not more concurrency on one
   core.
8. **Re-run with reasoning on**, which is what production does, to get a rate
   that can actually be planned against. Everything above was measured with it
   off, so none of these numbers describe the production workload.
