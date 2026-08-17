# Evertune Take-home Exercise: Adding Gemini 2.5 Flash

This repo contains a small sample of our LLM vendor integration. We'd like you to add support for Gemini 2.5 Flash on Google Vertex and report back on your findings.

## Solution at a glance

- [`llm/gemini/`](llm/gemini/): Vertex AI provider, response validation, structured errors, and token accounting.
- [`tests/`](tests/): offline tests for the provider and load harness.
- [`load_test.py`](load_test.py): bounded asynchronous load generation, retries, timeouts, and JSON reporting.
- [`FINDINGS.md`](FINDINGS.md): methodology, measured results, failure modes, costs, limitations, and production recommendations.
- [`results/README.md`](results/README.md): index of the curated, project-redacted evidence reports.

# Setup

You'll need the `gcloud` CLI installed and configured against our project, which we will provide for you.

## Prerequisites

- Python 3.11 or newer (`asyncio.timeout` is used by the load harness).
- The Google Cloud CLI (`gcloud`).
- Access to a Google Cloud project with Vertex AI and Gemini 2.5 Flash available.
- Application Default Credentials for that project.

Create an isolated environment and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Authenticate the local application libraries:

```bash
gcloud auth application-default login
```

This is separate from signing the `gcloud` CLI in. The Python SDK uses Application Default Credentials, not necessarily the account selected by `gcloud auth login`.

Configure the current shell. These exports do not permanently change the global Google Cloud configuration:

```bash
export GOOGLE_CLOUD_PROJECT="$(gcloud config get-value project)"
export GOOGLE_CLOUD_LOCATION="us-central1"
export GOOGLE_VERTEX_MODEL="gemini-2.5-flash"
export GOOGLE_CLOUD_QUOTA_PROJECT="$GOOGLE_CLOUD_PROJECT"
```

`GOOGLE_CLOUD_QUOTA_PROJECT` attributes quota usage to the intended project. Without it, end-user credentials can produce a quota-project warning or unexpected quota behavior.

The application fails locally if `GOOGLE_CLOUD_PROJECT` is absent. An authentication, permission, API-enable, or model-availability error should be resolved before increasing request count or concurrency.

## Offline verification

Run the complete test suite:

```bash
python -m pytest -q -p no:cacheprovider
```

The tests inject fake clients and providers. They do not contact Vertex AI and do not create billable model requests.

## Billable smoke test

The following command makes exactly one measured Vertex request. Thinking is disabled and output is capped to keep the experiment bounded:

```bash
python load_test.py \
  --project "$GOOGLE_CLOUD_PROJECT" \
  --location "$GOOGLE_CLOUD_LOCATION" \
  --model "$GOOGLE_VERTEX_MODEL" \
  --thinking-budget 0 \
  --max-output-tokens 256 \
  --requests 1 \
  --concurrency 1 \
  --timeout-seconds 30 \
  --warmup-requests 0 \
  --workload-name short_answers_smoke \
  --output results/smoke.json
```

Inspect the report before increasing load. Confirm the success count, latency, token usage, error fields, and effective configuration.

## Load testing

The harness uses closed-loop workers: each worker sends its next request only after its previous logical request completes. This bounds the number of in-flight requests, but it does not model an open-loop arrival rate.

A representative raw-provider run is:

```bash
python load_test.py \
  --project "$GOOGLE_CLOUD_PROJECT" \
  --location "$GOOGLE_CLOUD_LOCATION" \
  --model "$GOOGLE_VERTEX_MODEL" \
  --thinking-budget 0 \
  --max-output-tokens 256 \
  --requests 100 \
  --concurrency 5 \
  --timeout-seconds 30 \
  --warmup-requests 3 \
  --max-retries 0 \
  --workload-name short_answers_raw \
  --output results/raw.json
```

This records upstream failures directly. It is the correct mode for measuring raw provider reliability.

To measure user-visible behavior with bounded retries for HTTP 429 and 5xx responses:

```bash
python load_test.py \
  --project "$GOOGLE_CLOUD_PROJECT" \
  --location "$GOOGLE_CLOUD_LOCATION" \
  --model "$GOOGLE_VERTEX_MODEL" \
  --thinking-budget 0 \
  --max-output-tokens 256 \
  --requests 100 \
  --concurrency 5 \
  --timeout-seconds 30 \
  --warmup-requests 3 \
  --max-retries 2 \
  --retry-base-delay-seconds 0.5 \
  --retry-max-delay-seconds 8 \
  --workload-name short_answers_retry \
  --output results/retry.json
```

Retries use exponential backoff with full jitter. The report retains logical requests, physical attempts, recovered error codes/statuses, and cumulative backoff delay so retries cannot silently hide upstream instability.

Timeouts are not retried. A timeout does not prove Vertex stopped processing the request, so an automatic retry could duplicate work or billing.

All live commands are billable. Start with a smoke test, review each stage, and increase concurrency gradually. Do not treat a single run as a permanent capacity guarantee: pay-as-you-go Gemini uses shared capacity whose availability varies over time.

## Important controls

| Control | Default | Purpose |
|---|---:|---|
| `--requests` | `20` | Number of measured logical requests. |
| `--concurrency` | Provider default (`5`) | Maximum closed-loop workers. |
| `--warmup-requests` | `0` | Sequential calls excluded from measured latency but included in total usage. |
| `--timeout-seconds` | `30` | Timeout applied to each physical attempt. |
| `--temperature` | `0.2` | Sampling temperature. |
| `--thinking-budget` | SDK/model default | `-1` for dynamic, `0` to disable, or a positive token budget. |
| `--max-output-tokens` | SDK/model default | Hard output-token limit when supplied. |
| `--max-retries` | `0` | Additional attempts for HTTP 429/5xx responses. |
| `--include-answers` | Off | Persist complete answers for qualitative review. |
| `VERTEX_PARALLELISM` | `5` | Provider fallback when `--concurrency` is omitted. |

Run `python load_test.py --help` for the complete option list.

## Reports and privacy

Each JSON report contains:

- Exact experiment configuration.
- Separate warm-up and measured-phase timing/usage.
- Successful, failed, and all-attempt latency distributions.
- Request and token throughput.
- Separate visible-output, thinking-token, and combined generated-token metrics.
- Raw per-request timing, token, retry, and error data, including failed-response usage when Gemini supplies it.

The harness always records answer length but stores answer text only when `--include-answers` is present. Do not enable answer capture for sensitive prompts without an explicit data-retention decision. Provider error messages are also retained and can contain operational details, so treat every report according to the workload's data classification.

Reports include the configured project identifier by default for reproducibility. Redact it before sharing outside the authorized project context. The selected reports in [`results/`](results/README.md) have already been redacted.

# What to build

Implement Gemini 2.5 Flash as a provider in this system, and demonstrably prove it will hold up at production scale. We care about both halves of that sentence: a working integration *and* the evidence that it will not fall over when we point real traffic at it.

How you structure the code is up to you — the existing providers are a reference, not a template. If something about Gemini doesn't fit those patterns, deviate and tell us why.

For the "prove it works at scale" half: design and run whatever load tests, harnesses, or experiments you'd want to see before signing off on this for production. Show us the numbers, the failure modes you uncovered, and the headroom (or lack thereof) you found.

# Deliverables

We're less interested in a "completed checklist" and more interested in what you learned. In your write-up, we'd like to see:

- How the integration behaves under realistic load. Pick a workload, run it, and tell us what you observed.
- Anything you discovered about this model — quirks, failure modes, parameters that mattered, things that surprised you compared to other LLMs you've used.
- Decisions you made and the tradeoffs behind them. If you tried something that didn't work, that's worth including too.
- What you'd want to do next if this were going to production, and what you'd want to know before getting there.

# Findings

See [FINDINGS.md](FINDINGS.md) for the methodology, measured results, reproduced 429 failure mode, tradeoffs, costs, limitations, and production recommendations. The curated raw evidence is indexed in [`results/README.md`](results/README.md).
