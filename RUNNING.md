# Operating the harness

How to run the tests, issue a real batch, and read what comes back.

Commands below assume the virtualenv. On Windows use `.venv/Scripts/python.exe`;
with the venv activated, or on POSIX, plain `python` works. `python` is used
throughout for brevity.

---

## 1. Setup

You need the `gcloud` CLI configured against the project, and Application
Default Credentials.

```bash
gcloud auth application-default login
gcloud config set project evertune-tests

python -m pip install -r requirements.txt
```

Check ADC is working:

```bash
gcloud auth application-default print-access-token >/dev/null && echo OK
```

**`aiohttp` should not be installed.** The SDK picks its async transport at
client construction: `aiohttp` if importable, otherwise `httpx`. A contract
test fails if this changes.

Not because unbounded pooling is worse than httpx's default of 100 — for
probing high concurrency it is arguably better, and the original hazard was
that 100 was a *silent* cap rather than that caps are good. Three narrower
reasons:

- **It changes with no diff.** A dependency someone adds for an unrelated
  reason swaps the transport under every request.
- **The startup assertion goes with it.** `assert_transport_pinned` checks the
  live pool against configured concurrency; there is no equivalent wired up on
  the aiohttp path, so a misconfigured run stops being caught.
- **The backstop moves somewhere worse.** A bounded pool queues excess
  requests in memory, holding no OS resources. Unbounded, every admitted
  request opens a socket immediately, so the real limit becomes file
  descriptors and ephemeral ports — and exhausting those produces connection
  resets that look exactly like vendor-side rejection.

In a correctly configured run the pool is rarely the binding constraint
anyway: the regulator bounds in-flight requests, and config validation
requires `regulator.max_concurrent <= provider.max_concurrent`. The third
point matters most for paths that bypass the regulator, such as
`scripts/verify_vertex.py`.

---

## 2. Running the tests

Everything runs offline. No network, no quota.

```bash
python -m pytest                    # all of it
python -m pytest -v                 # one line per test
python -m pytest -x                 # stop at the first failure
python -m pytest --lf               # only what failed last time
python -m pytest -s                 # let print() through
```

**Narrowing down** — file, class, or a single test:

```bash
python -m pytest tests/test_regulator.py
python -m pytest tests/test_regulator.py::TestTokenBudget
python -m pytest tests/test_regulator.py::TestTokenBudget::test_float_dust_does_not_stall_admission
python -m pytest -k "clipped or throttle"     # match by name, across all files
```

Test files mirror source files:

| Test file | Covers |
|---|---|
| `test_faults.py` | Vendor-neutral fault taxonomy |
| `test_gemini_faults.py` | Gemini SDK error mapping |
| `test_gemini_classify.py` | Reading a Gemini response, dispositions |
| `test_gemini_transport.py` | Connection pool, SDK contract tests |
| `test_gemini_auth.py` | Credentials and preflight |
| `test_gemini_provider.py` | The adapter |
| `test_retry.py` | Retry policy |
| `test_regulator.py` | Admission control |
| `test_ledger.py` | Durable results, resume |
| `test_telemetry.py` | Host metrics |
| `test_executor.py` | The worker pool, end to end with a fake provider |
| `test_config.py` | Config layering, run descriptor |
| `test_pipeline_run.py` | Work lists, dry-run estimate, CLI |

One test is skipped by design (`psutil` absent), and one `DeprecationWarning`
comes from the SDK itself, not from this code.

---

## 3. Verifying against Vertex

Four live requests, about a minute, fractions of a cent. Confirms auth works
and re-establishes the model's behaviour:

```bash
python scripts/verify_vertex.py
```

It runs a baseline request, one with a deliberately undersized output cap
(which should come back `clipped`), the same prompt with the cap sized
correctly, and one with reasoning disabled.

---

## 4. Running a batch

**Dry run is the default.** Nothing is issued without `--confirm`.

```bash
python pipeline_run.py --work workloads/geo_sample.json
```

```
workload    workloads/geo_sample.json  (16 requests)
            Real-domain GEO corpus: brand rankings, head-to-head comparisons...
results     results/geo_sample
resume      True  (skipping 0 already complete)
provider    gemini-2.5-flash @ us-central1
workers     8   pool 8
budget      60,000 output tokens/min, max 8 in flight
estimate    16 requests, ~13,872 billed output tokens, ~$0.03 (rates unverified)

dry run: nothing issued. Re-run with --confirm to spend quota.
```

Then issue it:

```bash
python pipeline_run.py --work workloads/geo_sample.json --confirm
```

A workload carries its own configuration, so there is no `--config` flag —
one file fully describes an experiment. CLI flags still override it, for
sweeping a single dimension without editing the file.

### Flags

| Flag | Effect |
|---|---|
| `--work PATH` | Workload JSON file (required) |
| `--confirm` | Actually issue requests |
| `--run NAME` | Results subfolder name (default: the workload's name) |
| `--limit N` | Only the first N requests |
| `--concurrency N` | Max in flight — sets **both** the pool and the regulator |
| `--token-budget N` | Output tokens per minute |
| `--workers N` | Worker tasks |
| `--deadline-s N` | Stop after N seconds |
| `--persist MODE` | `all` (default), `observations` (drop answer text), `none` |
| `--no-resume` | Reissue everything, ignoring prior records |
| `--progress-every N` | Progress line frequency |

Use `--concurrency` rather than setting the pool and regulator separately.
Setting only one either caps the run below its configured concurrency or lets
the regulator admit more requests than the pool can carry — and config
validation rejects the second case.

### Resume

Rerunning the same command resumes. Items already recorded with an outcome that
cannot change on a reissue are skipped:

| Reissued | Skipped |
|---|---|
| `throttled`, `upstream_fault`, `link_fault`, `deadline_exceeded`, `void`, `clipped` | `complete`, `prompt_blocked`, `content_refused`, `malformed_request` |

`clipped` is reissued because it is usually a mis-sized output cap, which is
fixable. Reissuing a prompt block would buy an identical answer and a second
bill.

### Persistence

The two streams can be switched off independently, from the workload's
`config.ledger` block or with `--persist`:

| Mode | Writes | Use |
|---|---|---|
| `all` | both streams | Normal runs |
| `observations` | performance only | Load testing — every metric survives at roughly half the IO |
| `none` | nothing | Establishing that the ledger is not the bottleneck |

**`--persist none` and `--persist observations` disable resume**, because
resume reads observations. A rerun will reissue every request and pay again.
The driver warns loudly when this applies.

Measured on three otherwise identical 8-request runs:

| mode | bytes written | upstream p50 | throughput |
|---|---|---|---|
| `all` | 13,801 | 4,433ms | 1.22 req/s |
| `observations` | 6,393 | 4,638ms | 0.51 req/s |
| `none` | 0 | 4,394ms | 1.20 req/s |

Write volume halves as expected. **Throughput does not improve** — and the
middle run being slowest while writing least is the proof: its `upstream_p95`
was 10,539ms against ~6,400ms for the others, so one slow response from Vertex
moved it, not the disk. At ~5s per request, writing 14KB is nothing. The
setting earns its keep on short-output profiles at high request rates, and on
storage volume at scale — not on latency here.

### Interrupting

`Ctrl-C` stops taking new work but lets in-flight requests finish — they are
already paid for. The run is resumable afterwards.

---

## 5. Writing a workload

A workload is one JSON file that fully describes an experiment: the
configuration it runs at, then the requests. Hand someone the file and they can
reproduce your run exactly — there is no second file to remember, and no
question about which settings were in force when the numbers were taken.

```json
{
  "name": "geo_sample",
  "description": "what this experiment is for",
  "config": {
    "workers": 8,
    "provider":  { "location": "us-central1", "max_concurrent": 32 },
    "regulator": { "token_budget_per_min": 60000, "max_concurrent": 32 },
    "profiles":  { "brand_ranking": { "thinking_budget": 1024 } }
  },
  "defaults": { "profile": "brand_ranking", "system_prompt": "You are a market research assistant." },
  "requests": [
    { "item_id": "rank-0001", "question": "List the top 5 running shoe brands...",
      "template_id": "top5-v1", "category": "running shoes", "brands_asked": ["Nike", "Hoka"] }
  ]
}
```

Only `requests` is required. Every key `config` accepts is documented in
`config/schema.py`, and the shipped workloads are the worked examples —
`geo_sample.json` for a plain batch, `basic_no_persistence/sweep_c0250.json`
for a load test.
`defaults` supplies fields every request shares, so a system prompt is written
once rather than once per line, and any request can override them.

| Request field | Purpose |
|---|---|
| `item_id` | Identity. Resume keys on it, so duplicates are rejected |
| `question` | The prompt |
| `profile` | Which config profile shapes the request |
| `system_prompt` | System instruction |
| `template_id` | Traces a systematic refusal or clipping rate back to a template |
| `category`, `audience`, `brands_asked` | Domain context, passed through |
| *anything else* | Carried into the observation record verbatim |

Malformed files fail with the offending element named — `requests[3] missing
['question']`, `unknown top-level keys ['reqests']` — rather than being
silently half-read.

`workloads/geo_sample.json` is a 16-request real-domain corpus: real brands,
real categories, three template shapes. **It is a stand-in for the production
corpus, not a generator.** Use real prompts — reasoning length depends on how
hard the model finds the question, so invented prompts of the right token
length still cost and take the wrong amount.

One tradeoff worth knowing: a JSON array is parsed whole, where JSONL could be
streamed. At GEO scale that is comfortable (100k requests is roughly 30MB), but
a corpus large enough to strain memory would want its requests back in a
separate streamable file.

---

## 6. Configuration

Layered, lowest precedence first: code defaults → the workload's `config`
block → environment → CLI flags.

Configuration lives inside the workload file (§5) — there is no separate
config file and no `--config` flag. Copy a `config` block from one of the
shipped workloads and edit it.

```jsonc
"config": {
  "workers": 8,
  "run_dir": "results",
  "resume": true,

  "provider": {
    "location": "us-central1",
    "model": "gemini-2.5-flash",
    "max_concurrent": 32          // sizes the HTTP connection pool
  },

  "regulator": {
    "token_budget_per_min": 60000, // a spend control, not a vendor quota
    "max_concurrent": 32,
    "burst_seconds": 10.0
  },

  "ledger": {
    "observations": true,          // off disables resume
    "responses": true              // off keeps every metric at half the IO
  },

  "profiles": {
    "brand_ranking": {
      "projected_output_tokens": 600,
      "thinking_budget": 1024,     // 0 disables reasoning; null or -1 = model chooses
      "output_margin_tokens": 256,
      "min_expected_chars": 32,    // shorter than this counts as clipped
      "temperature": 0.0
    }
  }
}
```

(Shown with comments for explanation; real JSON has none.)

Environment variables `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` and
`GEMINI_MODEL` override the file.

`max_output_tokens` is normally **derived** as
`projected + thinking_budget + margin`, not set directly. Reasoning and visible
output share one allowance, so a cap sized to the expected answer alone returns
empty HTTP 200s.

**If you want unbounded reasoning, set the cap explicitly.** `thinking_budget`
of `null` or `-1` lets the model choose its own budget — but the derivation
then has no budget to draw headroom from, so the cap *shrinks* (to 856 on the
defaults) exactly as reasoning becomes free to grow. Override it:

```json
"profiles": {
  "unbounded": { "thinking_budget": -1, "max_output_tokens": 8192 }
}
```

The driver warns before issuing anything if a profile has unbounded thinking
and no explicit cap:

```
WARNING  profiles.brand_ranking: thinking is unbounded (thinking_budget=-1) but
         the output cap is only 856 tokens, derived without any thinking
         headroom. Reasoning will very likely consume it and return empty
         HTTP 200s recorded as 'clipped'.
```

---

## 7. Reading the results

```
results/<name>/observations-0.jsonl   one object per request: outcome, timings, cost
results/<name>/responses-0.jsonl      one object per request: the answer text
results/<name>/run.json               config snapshot, environment, run report
```

**Two streams, not one file per request.** Sixteen requests give sixteen
*lines* in each file. The `-0` is the worker index — one file per worker, so a
future multi-process run adds `observations-1.jsonl` and so on.

They are split because they are read for different reasons and differ greatly
in size: on the measured runs the answer text was **51-54% of all bytes
written**, and that share rises with output length. A load test that never
looks at what the model said was paying roughly double the write bandwidth
for it. Disabling the response stream keeps every performance number.

Observations keep the grouping dimensions (`template_id`, `category`,
`brands_asked`) because "which template is slowest" is a question about that
file, plus `answer_chars` — how clipping shows up in aggregate, for one
integer rather than a second file read. Responses carry only join keys, the
text, and `disposition`, so mention counting can exclude truncated answers
without a join.

Rejoin them on `(batch_id, item_id)`:

```python
from engine.ledger import join_run
for row in join_run("results/geo_sample"):
    ...   # observation fields plus `answer`
```

`run.json` embeds the full resolved config, SDK versions, hostname and git
revision (with `-dirty` if the tree did not match). Results whose configuration
is unknown cannot be interpreted later, which is exactly when someone asks.

Quick looks:

```bash
python -c "
import sys; sys.path.insert(0,'.')
from engine.ledger import read_run
from collections import Counter
recs = list(read_run('results/geo_sample'))
print(Counter(r['disposition'] for r in recs))
print('billed', sum(r['billed_output_tokens'] for r in recs))
"
```

Or with DuckDB, straight off the files with no ingest step:

```sql
SELECT profile,
       count(*) FILTER (WHERE disposition = 'complete') AS complete,
       count(*) FILTER (WHERE disposition = 'clipped')  AS clipped,
       quantile_cont(elapsed_ms, 0.95)                  AS p95
FROM 'results/*/observations-*.jsonl'
GROUP BY profile;
```

### The run report

```
attempted     16 (skipped 0)
dispositions  {'complete': 16}
completion    100.0%   clipped 0.0%
duration      15.1s   throughput 1.06 req/s
tokens        in=459  billed_out=11,643
latency ms    p50=5739 p95=8784 p99=9120 max=9204
of which      upstream p95=8784  queue p95=7312  gate p95=1787
host          loop lag max=14ms  cpu max=2.4  rss max=123MB
```

**`clipped` is a data-integrity failure, not a warning.** A truncated ranking
arrives as HTTP 200 and flows into analysis as valid data, skewing mention
counts in a direction nothing downstream can detect. Any non-zero clipped rate
means the output cap is wrong for that profile.

---

## 7a. Telemetry and charts

Every run writes a time series to `results/<name>/telemetry.csv` — one row per
sample, fixed column order, straight into matplotlib, pandas or a spreadsheet:

```
t_s, loop_lag_ms, active_tasks, cpu_percent, rss_mb, open_descriptors,
disk_read_kb_s, disk_write_kb_s, requests_done, requests_per_s,
input_tokens_per_s, output_tokens_per_s, in_flight
```

**Sampling runs on its own thread, not on the event loop.** That matters for
correctness, not just speed: an earlier coroutine sampler was starved by the
exact condition it existed to measure — a saturated loop produced *one* sample
where a healthy run produced eight. A thread is scheduled by the OS, keeps
sampling while the loop is jammed, and does its writing there too, so the time
series costs the request path nothing. Loop lag is still measured, from
outside: the sampler posts a callback and, if one is still pending at the next
tick, *its age is the lag*.

`--telemetry-interval N` sets the cadence (default 1s).

### Analysis

```bash
python scripts/analyze.py results/geo_sample
python scripts/analyze.py results/geo_sample --by template_id
python scripts/analyze.py results/geo_sample --charts
python scripts/analyze.py results/geo_sample --json > report.json
```

`--by` groups on any observation field — `template_id`, `category`, `profile`,
`audience`, or anything your workload added. `--charts` writes PNGs into
`results/<name>/charts/`:

| File | Shows |
|---|---|
| `timeseries.png` | req/s, tokens/s (in vs out), in-flight, CPU, loop lag, disk IO |
| `distribution.png` | latency and billed-token histograms |
| `breakdown.png` | where request-seconds went, and how requests resolved |
| `by_<field>.png` | p50/p95 and mean cost per group |

Each measure gets its own panel rather than sharing an axis — two scales on
one pair of axes invites reading a crossing as meaningful when it is an
artefact of the scaling.

### Where the time actually goes

The run report and `analyze.py` both print this, and it is the fastest way to
find the constraint:

```
where request-seconds went
  waiting upstream           70.2%
  queued for worker          26.7%
  gated by budget             3.1%
  other overhead              0.0%
  writing                     0.0%
  decoding                    0.0%
```

These are request-seconds summed across all requests, so at concurrency N the
total exceeds wall-clock by roughly N — the shares are the point, not the
absolute figure. On the run above: two thirds waiting on Vertex, a quarter
queued because 16 requests were sharing 8 workers, and **writing results
rounds to zero**.

---

## 8. Load testing

The point is to find where throughput stops rising, and to know **whose** limit
you hit. Vary one thing at a time against the same workload:

```bash
for c in 4 8 16 32 64; do
  python pipeline_run.py --work workloads/geo_sample.json \
      --run "sweep-c$c" --concurrency $c --token-budget 10000000 --confirm
done
```

The large `--token-budget` takes our own regulator out of the picture so the
concurrency bound is the only thing under test. Compare across runs.

### Reading the three latency numbers

This split is the whole reason the harness exists. One "latency" number cannot
tell you which of these you are looking at:

| Signal | Means | What to do |
|---|---|---|
| `queue p95` high | Requests waiting for a free worker | Raise `--workers` |
| `gate p95` high | Our own budget held requests back | Raise `--token-budget` |
| `upstream p95` high | Vertex genuinely took that long | Accept it, or shorten outputs |
| `throttle_signals > 0` | Vertex refused us | You have found the vendor's limit |
| `loop lag max` high | **This process** was the constraint | More processes, or less work per process |

A capacity number taken while `loop lag` was high describes this machine, not
Vertex.

### What a healthy baseline looks like

From the 16-item run above, at concurrency 8:

- 100% completion, zero clipping, **zero throttles**
- 1.06 req/s — this was our own 60k tokens/min budget, not a Vertex limit
- Host idle: 14ms loop lag, 2.4% CPU, 123MB RSS
- Reasoning was **78% of billed output** (2,548 visible vs 9,095 reasoning)
- Billed output varied 282 → 1,069 tokens on near-identical prompts

That last point matters: output length varies nearly 4× because *reasoning*
varies, and reasoning depends on how hard the model finds the question. It
cannot be predicted from the answer length you asked for.

### Known limits of the measurement

- **Telemetry is starved by the condition it measures.** A saturated loop
  cannot schedule the sampler, so a degraded run produces *fewer* samples than
  a healthy one. Peaks survive; duty cycle does not. A low sample count over a
  long run is itself a symptom.
- **There is no per-project quota on this model.** Capacity comes from a shared
  regional pool, so a ceiling measured once is a sample, not a constant. Repeat
  across times of day before quoting a number.
- **Prices in the dry-run estimate are unverified** against an invoice. Token
  counts in the records are exact; the dollar figure is indicative.

---

## 9. Troubleshooting

**`PERMISSION_DENIED ... serviceusage.services.use`**
The account lacks `roles/serviceusage.serviceUsageConsumer`. Only affects quota
inspection (`gcloud alpha quotas info list`) and setting an ADC quota project.
Vertex calls still work. `gcloud alpha services quota list` uses a different
path and does work.

**`Your application has authenticated ... without a quota project`**
Cosmetic; requests succeed. Fixing it needs the permission above.

**`TransportPinningError: SDK selected the aiohttp transport`**
`aiohttp` has become importable, so the SDK switched transport and pools
without bound. Uninstall it, or pin it deliberately and re-derive every
capacity number — figures from before and after are not comparable.

**`TransportPinningError: connection pool allows N but concurrency is M`**
The pool would cap the run below its configured concurrency, so the ceiling
measured would be ours. Use `--concurrency`, which sets both.

**`ValueError: regulator.max_concurrent (X) exceeds provider.max_concurrent (Y)`**
Same problem caught at config load. Use `--concurrency`.

**Run says "nothing to do: every item is already complete"**
Resume is working. Use `--no-resume`, a different `--run` name, or delete the
run directory.

**High `clipped` rate**
The output cap is too small for the reasoning that profile provokes. Raise
`projected_output_tokens` or `output_margin_tokens`. Do not raise
`min_expected_chars` to hide it.

**A request took 20+ seconds on the first call of a run**
Should no longer happen — preflight resolves credentials before the run starts.
If it does, check the `preflight:` line in the output for where the time went.
