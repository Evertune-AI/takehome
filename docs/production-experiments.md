# Production experiments

These experiments complement the single-workload concurrency ramps. Inspect
each plan before making Vertex AI requests. Result files are written beneath
the ignored `load_results/` directory.

## LT-12: mixed-workload soak

This test runs for 15 minutes at concurrency 75 using a deterministic mix of
70% short discovery, 20% brand analysis, 8% campaign planning, and 2%
output-heavy reporting requests. The summary contains aggregate metrics and a
separate latency/success breakdown for every workload, so fast requests cannot
hide failures in the complex slice.

```bash
source .env
.venv/bin/python scripts/load_test.py \
  --suite docs/outdoor-geo-mixed-soak.json \
  --dry-run
.venv/bin/python scripts/load_test.py \
  --suite docs/outdoor-geo-mixed-soak.json
```

Change the concurrency in the manifest if the production limit selected from
the capacity ramp is lower than 75. Before signoff, require both the aggregate
and every workload slice to meet the chosen latency and failure-rate SLO.

## Local resilience and fault injection

This deterministic experiment makes no network calls. It exercises a candidate
three-attempt retry policy against injected 429, 503, timeout, permanent-auth,
and retry-exhaustion sequences. The generated report records every attempt,
whether the error was retryable, and the applied exponential backoff.

```bash
.venv/bin/python scripts/fault_injection.py --dry-run
.venv/bin/python scripts/fault_injection.py
```

This validates policy behavior, not the production integration: the Gemini
provider still has no automatic retries. Use the results to decide whether the
application, a shared provider wrapper, or upstream job infrastructure should
own retries. Add jitter before using the illustrated policy in production.

## LT-13: output and thinking controls

This sequential suite applies four output-control combinations to the same
output-heavy prompt:

| Case | Maximum output tokens | Thinking budget |
| --- | ---: | ---: |
| A | 256 | 0 |
| B | 1,024 | 0 |
| C | 1,024 | 512 |
| D | 2,048 | 1,024 |

```bash
source .env
.venv/bin/python scripts/load_test.py \
  --suite docs/outdoor-geo-output-controls.json \
  --dry-run
.venv/bin/python scripts/load_test.py \
  --suite docs/outdoor-geo-output-controls.json
```

Each raw response records candidate tokens, thinking tokens, total billed output
tokens, finish reason, latency, and answer text. Compare latency and token use,
but also inspect whether the constrained answer remains complete and useful.
`MAX_TOKENS` is an expected outcome for the tight configurations, not by itself
a provider failure.

The load harness also accepts these controls for ad-hoc tests:

```bash
.venv/bin/python scripts/load_test.py --dry-run \
  --max-output-tokens 1024 \
  --thinking-budget 512
```
