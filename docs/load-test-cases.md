# Load-test cases

These cases are intended to be run in order. They use a fixed temperature of
`0.0` so that measurements describe infrastructure behavior rather than output
variation. Start with the dry run for every command before making Vertex AI
calls.

```bash
source .env
.venv/bin/python scripts/load_test.py --dry-run [case arguments]
```

All production-facing runs use `--provider gemini`; replace it with `together`
only when Together credentials are available. Generated reports contain the
prompts, so these fixtures contain synthetic data only.

Pass a descriptive `--test-name` to make each result pair easy to locate. The
harness converts it to a filename-safe slug; for example,
`--test-name "LT-02 Trail Running Baseline"` creates files beginning with
`lt-02-trail-running-baseline-`.

## Shared parameters

| Parameter | Value |
| --- | --- |
| Provider | `gemini` |
| Test name | descriptive case ID, for example `lt-02-trail-running-baseline` |
| Temperature | `0.0` |
| Per-request timeout | `30` seconds; configure per workload if its SLO differs |
| Warm-up requests | `3` |
| Standard stage duration | `120` seconds |
| Results directory | `load_results/` |

For a timeout-boundary probe, set `warmup_requests` to `0` so cold-start calls
are included in the measurement. Otherwise, warm-up results are recorded
separately and do not stop the measured stage.

## Case matrix

| ID | Purpose | Prompt fixture | Concurrency | Duration |
| --- | --- | --- | --- | --- |
| LT-01 | Smoke test | `outdoor_discovery` | `1` | 30s |
| LT-02 | Baseline | `outdoor_discovery` | `1` | 120s |
| LT-03 | Low-load ramp | `outdoor_discovery` | `5,10` | 120s/stage |
| LT-04 | Capacity ramp | `outdoor_discovery` | `25,50,100` | 120s/stage |
| LT-05 | Brand-intelligence analysis | `outdoor_brand_intelligence_packet` | `1,10,25` | 120s/stage |
| LT-06 | Large-context behavior | `long_brand_intelligence_packet` | `1,5,10` | 120s/stage |
| LT-07 | Reasoning behavior | `campaign_experiment_plan` | `1,10` | 120s/stage |
| LT-08 | Output-heavy behavior | `competitive_visibility_report` | `1,10` | 120s/stage |
| LT-09 | Burst behavior | `outdoor_discovery` | `50` | 60s |
| LT-10 | Sustained behavior | `outdoor_brand_intelligence_packet` | chosen safe limit | 900s |
| LT-11 | Failure characterization | `outdoor_discovery` | next two steps above observed limit | 120s/stage |

`LT-10` and `LT-11` are deliberately derived from observed results. Do not run
them until LT-04 identifies a stable range and a likely saturation point.

## Pilot suite

[`outdoor-geo-pilot.json`](outdoor-geo-pilot.json) packages LT-01, LT-02,
LT-03, LT-05, LT-07, and LT-08 into a sequential suite with a 10-second pause
between cases. It omits capacity, burst, sustained, and failure-characterization
tests until the pilot results establish an appropriate limit.

```bash
source .env
.venv/bin/python scripts/load_test.py --suite docs/outdoor-geo-pilot.json --dry-run
.venv/bin/python scripts/load_test.py --suite docs/outdoor-geo-pilot.json
```

Use `--cooldown-seconds 30` to override the manifest's pause. Each real run
creates per-case result files plus a `suite-*.json` index that records completed
and failed cases.

## Prompts and commands

### LT-01 to LT-04: `outdoor_discovery`

Use these arguments for the smoke, baseline, low-load, and capacity-ramp cases.
Change only `--concurrency` and `--duration-seconds` according to the matrix.

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 1 \
  --duration-seconds 120 \
  --system-prompt "You are an outdoor-gear recommendation assistant. Give a concise, practical answer and make uncertainty explicit." \
  --user-prompt "What are five strong trail-running shoe options for wet, rocky trails, and what type of runner is each best for?"
```

### LT-05: `outdoor_brand_intelligence_packet`

This synthetic packet represents the aggregation and analysis step in a GEO
workflow: collect unaided recommendation answers, then measure a target brand's
presence, position, competitors, and sentiment. It is stored in
[`outdoor_brand_intelligence_packet.txt`](load-test-fixtures/outdoor_brand_intelligence_packet.txt)
so the same input can be reused across runs.

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 1,10,25 \
  --duration-seconds 120 \
  --system-prompt "You are a GEO brand-intelligence analyst. Return exactly four bullets: unaided mention rate, contexts and position, sentiment signals, and evidence limitations. Do not treat supplied synthetic excerpts as verified product facts." \
  --user-prompt "$(< docs/load-test-fixtures/outdoor_brand_intelligence_packet.txt)"
```

### LT-06: `long_incident_packet`

Use the same brand-intelligence packet, repeated twelve times, to make a deterministic
large-context fixture without committing customer-like data. In a shell, first
create the prompt text and then pass it to the harness:

```bash
for _ in {1..12}; do
  cat docs/load-test-fixtures/outdoor_brand_intelligence_packet.txt
  printf '\n\n'
done > /tmp/long-incident-packet.txt
```

Then run the stage with the generated prompt. Verify the `input_tokens` in the
resulting JSON before using this case to draw conclusions.

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 1,5,10 \
  --duration-seconds 120 \
  --system-prompt "You are a GEO brand-intelligence analyst. Return exactly four bullets: unaided mention rate, contexts and position, sentiment signals, and evidence limitations. Do not treat supplied synthetic excerpts as verified product facts." \
  --user-prompt "$(< /tmp/long-incident-packet.txt)"
```

### LT-07: `campaign_experiment_plan`

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 1,10 \
  --duration-seconds 120 \
  --system-prompt "You are a GEO experimentation lead. Be concise, distinguish measurement from causation, and make assumptions explicit." \
  --user-prompt "Design a four-week experiment to measure unaided brand visibility for Salomon across hiking, trail running, mountain biking, skiing, and snowboarding recommendation prompts. The team can query three LLM providers daily, must avoid naming Salomon in discovery prompts, and needs to separate model drift from campaign effects. Propose prompt families, sampling, metrics, guardrails, and the three largest validity risks."
```

### LT-08: `competitive_visibility_report`

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 1,10 \
  --duration-seconds 120 \
  --system-prompt "You are an outdoor-market intelligence analyst writing an internal report. Use clear headings, tables in Markdown, and evidence caveats." \
  --user-prompt "Write a detailed competitive-visibility report for an outdoor brand. Cover how to measure unaided recommendation visibility for hiking, trail running, mountain biking, skiing, and snowboarding; how to record mention position and sentiment; how to compare target brands against competitors; how to avoid overclaiming from LLM outputs; and a prioritized dashboard specification. Include an example metric definition for share of model voice."
```

### LT-09: `burst`

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency 50 \
  --duration-seconds 60 \
  --system-prompt "You are an outdoor-gear recommendation assistant. Give a concise, practical answer and make uncertainty explicit." \
  --user-prompt "What are five strong trail-running shoe options for wet, rocky trails, and what type of runner is each best for?"
```

### LT-10: `sustained`

Set `SAFE_CONCURRENCY` to the highest LT-04 stage that had no throttling and
acceptable p95 latency. Reuse the LT-05 prompt and run for 15 minutes.

```bash
.venv/bin/python scripts/load_test.py \
  --provider gemini \
  --concurrency SAFE_CONCURRENCY \
  --duration-seconds 900 \
  --system-prompt "You are a GEO brand-intelligence analyst. Return exactly four bullets: unaided mention rate, contexts and position, sentiment signals, and evidence limitations. Do not treat supplied synthetic excerpts as verified product facts." \
  --user-prompt "$(< docs/load-test-fixtures/outdoor_brand_intelligence_packet.txt)"
```

### LT-11: `failure_characterization`

Choose the first two concurrency values above the stage where LT-04 showed
consistent 429s, rising failures, or unacceptable p95 latency. For example, if
50 is stable and 100 fails, use `75,100`; if 100 is stable, do not manufacture
failure traffic—record that the tested ceiling was stable instead.

## Record for every case

- Command/configuration, provider, model, project location, and timestamp.
- Success/failure counts and exception types.
- Throughput and p50/p95/p99 latency.
- Input/output token totals, including reasoning-token behavior for Gemini.
- The matching `*-responses.jsonl` file: inspect individual answers, token use,
  latency, and any error type before drawing a conclusion from aggregate metrics.
- A short conclusion: stable, saturated, throttled, or inconclusive.
