# Gemini 2.5 Flash on Vertex — harness detail

Supporting material for [WRITEUP.md](WRITEUP.md), which carries the context and
the experimental results. This document holds the parts a reader may or may not
want: what I assumed and why, what limits a request can run into, how the thing
is built, every knob it exposes, and how to operate it.

1. [Questions and assumptions](#1-questions-and-assumptions) — what I would
   have asked, and what I assumed in place of an answer
2. [Existing practical bottlenecks](#2-existing-practical-bottlenecks) — the
   fifteen ceilings between a request and an answer, and which counter shows
   each one
3. [How the harness works](#3-how-the-harness-works) — architecture, and why
   each part exists
4. [What can be tuned](#4-what-can-be-tuned) — the full knob reference
5. [Using the harness](#5-using-the-harness) — commands, sweeps, reading a
   result

---

## 1. Questions and assumptions

Each question below is one I would have sent by email; beside it is the
assumption I made in its place. Every assumption is a configuration value
rather than a constant, so correcting one is an edit rather than a change. The
reasoning for working this way is in [WRITEUP.md §2](WRITEUP.md).

### Traffic shape + Scale

| Question I would have asked | What I assumed |
|---|---|
| What is the real request volume and cadence — requests/day, burst shape, one nightly batch or continuous arrival? | Batch-oriented: scheduled refreshes and queued report generation, latency budget in minutes rather than seconds. |
| What actually counts as "production scale" here — a sustained rate, a daily volume, or a deadline to clear a batch by? | The brief doesn't give a number, so I picked one myself: hundreds of requests/second, sustained. That's the harder reading of "production scale" and it's the one I sized against. A nightly batch that has to clear in two hours has very different economics, and phrasing the requirement as a completion deadline instead would convert directly into a rate. |
| Is there an interactive path with a tighter latency SLA? | No — everything is batch. This is why the load driver is closed-loop (workers pulling from a queue) rather than open-loop: for a batch workload the saturating driver *is* the production model. |
| What is the real mix of request profiles — short rankings versus long-form reports? | Predominantly short brand-ranking prompts. Profiles are configurable per workload so a different mix is a config change. |
| How many brands × categories × prompt variants per refresh, and how often? | Unknown, so nothing in the design depends on it. The work list is an input, not a fixed shape. |

### Data and correctness

| Question I would have asked | What I assumed |
|---|---|
| What is the retention requirement for raw responses, and are there confidentiality constraints on storing them? | Full response text must be retained, since mention counting and sentiment need it. Volume is non-trivial, which is part of why responses and performance data are now written to separate streams — you can keep one without the other. |
| Is a clipped (truncated) response ever acceptable to analysis, or must it be discarded and reissued? | Always discard. A truncated brand ranking returning three of five brands is *worse* than an outright failure, because it flows into analysis as valid data and skews mention counts in a direction nothing downstream can detect. |
| Does analysis need reproducible responses across runs, or is statistical aggregation over varied output acceptable? | Aggregation is acceptable. `temperature=0` is the default so reruns are comparable, but nothing asserts equality. |
| Is multi-vendor comparison a near-term requirement? | Assumed yes-ish: the provider layer is split so that vendor-neutral concepts (fault taxonomy, dispositions, retry) live apart from Gemini specifics, and a test enforces that the shared layer imports no vendor SDK. |

### Where the assumptions live 

None of them is a constant in the code. Each is a configuration value;
[§4](#4-what-can-be-tuned) names the key that controls it, and every run's
`run.json` records the values that run actually used, so a result can always be
traced back to the assumptions behind it. Three of the questions above have
since been settled by measurement rather than by asking — including one whose
assumed answer turned out to be simply false
([§2](#2-existing-practical-bottlenecks), row 13).

---

## 2. Existing practical bottlenecks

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
| 13 | **Per-project vendor quota** | Vertex | **none for this model** — measured, not assumed | Would be 429s at a fixed rate | `throttle_signals`; enumerated via `gcloud alpha services quota list` |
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
     ┌───────────────────────────┐  ┌──────────────┐
     │ RunConfig                 │  │  WorkItem[]  │
     │ validated, typed          │  └──────┬───────┘
     │ sizes the regulator,      │         │
     │ provider, pool and ledger │         ▼
     └───────────────────────────┘   ┌───────────┐
                                     │  Queue    │
                                     └─────┬─────┘
                       ┌───────────────────┼───────────────────┐
                       ▼                   ▼                   ▼
                  ┌─────────┐         ┌─────────┐         ┌─────────┐
                  │worker-0 │         │worker-1 │    …    │worker-N │  coroutines
                  └────┬────┘         └────┬────┘         └────┬────┘
                       └───────────────────┼───────────────────┘
                                           ▼
                             ┌───────────────────────────┐
                        ┌───►│  FlowRegulator            │  may this go out?
                        │    │  token budget + permits   │  → gate_delay_ms
                        │    └─────────────┬─────────────┘
                        │                  ▼
                        │    ┌───────────────────────────┐
              settle:   │    │  Gemini provider          │  retry, classification
              billed    │    │  pinned transport + pool  │  → upstream_ms
              tokens,   │    └─────────────┬─────────────┘
              429s      │                  ▼
                        │    ┌───────────────────────────┐
                        └────┤  GenerationResult         │  disposition, tokens,
                             │  12 dispositions          │  timings
                             └─────────────┬─────────────┘
                                           ▼
                             ┌───────────────────────────┐
                             │  RunLedger (queued, async)│
                             └──────┬─────────────┬──────┘
                                    ▼             ▼
                       observations-0.jsonl   responses-0.jsonl

     ┌─────────────────────┐
     │ HostTelemetry       │◄── executor.counters(): requests, tokens, in-flight
     │ own thread, 1s tick │
     │ never starved by    │──► telemetry.csv:  CPU, RSS, fds, disk IO, loop lag,
     │ a busy event loop   │                    req/s, tokens/s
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
the answer length you asked for. This was never practically used in the 
limited experiments run.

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

## 5. Using the harness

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

The experiments that used all of this, and what they found, are in
[WRITEUP.md §4](WRITEUP.md).
