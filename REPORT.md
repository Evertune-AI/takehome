# Gemini 2.5 Flash Provider Evaluation

## Executive Summary

Implemented Gemini 2.5 Flash using the google-genai SDK and evaluated it with ~47k sustained benchmark requests. A baseline benchmark characterized provider behavior without retries, while a second benchmark evaluated the production retry policy. Gemini scaled nearly linearly through 400 concurrent requests, and bounded retries restored 100% success at 800 concurrency without a measurable latency penalty. Based on these results, **I recommend a per-instance concurrency of 200 with horizontal scaling beyond 400.**

Detailed benchmark data, charts, and supporting metrics are available in [the baseline benchmark analysis](EXPERIMENT_1_NO_RETRIES_ANALYSIS.md) and [the retry benchmark analysis](EXPERIMENT_2_RETRIES_ANALYSIS.md).

---

# Implementation Decisions

The most significant implementation decisions were:

- **Native Gemini SDK:** Used `google-genai` instead of `google-cloud-aiplatform` for its native asynchronous client, which fit naturally into the existing async architecture.
- **Gemini-native API:** Used Gemini's native `contents` / `system_instruction` API instead of adapting Together's message format.
- **Retry policy:** Moved retry logic into a reusable `RetryingLLM` decorator to benchmark raw provider behavior and production retry behavior independently.
- **Blocked responses:** Raised a dedicated `GeminiBlockedResponseError` when Gemini returned `response.text == None`, making safety-filtered responses observable instead of silently returning empty output.

---

# Benchmark Methodology

The goal of the benchmark was to measure **sustained production behavior**, not simply maximize requests per second.

The benchmark was intentionally divided into two complementary runs: the baseline benchmark (retries disabled) to characterize Gemini's raw behavior under sustained load, and the retry benchmark (production retry policy enabled) to evaluate its impact on reliability, latency, and throughput.

Both runs shared the same methodology:

- **Closed-loop concurrency** instead of target RPS, matching how the production integration issues requests.
- **90-second sustained runs** at each concurrency level to expose behaviors that short burst tests often miss.
- **Warm-up requests** before measurement to eliminate connection setup, authentication, and DNS resolution from latency measurements.
- **Continuous resource monitoring** (CPU, memory, event-loop lag, open file descriptors, achieved concurrency) to distinguish provider degradation from limitations of the benchmark client itself.

### Reproducing the Benchmarks

Both benchmarks share the same worker-pool/warmup/resource-monitoring harness (`tests/performance/parallelism_harness.py`); each script only differs in which LLM instance it constructs and where it writes results.

Baseline benchmark (bare Gemini, no retries):

```bash
python -m tests.performance.exp1_parallelism \
    --parallelism-levels 1,25,100,200,400,800 \
    --duration-seconds-per-level 90
```

Retry benchmark (`RetryingLLM`-wrapped Gemini, retries enabled):

```bash
python -m tests.performance.exp2_retries \
    --parallelism-levels 200,400,800 \
    --duration-seconds-per-level 90
```

Each run writes `raw.jsonl`, `manifest.json`, and `resource_samples.jsonl` to `tests/performance/results/<experiment>/<run_id>/`. Add `--dry-run` to either command to print the planned run without making any live requests.

Generate a report from a completed run with:

```bash
python -m tests.performance.analyze_parallelism \
    --results-dir exp2_retries \
    --run-id <run_id>
```

`--results-dir` accepts either a bare experiment name (resolved under `tests/performance/results/`) or a full path, and `--run-id` defaults to the most recent run if omitted.

---

# Results

Supporting benchmark data, charts, and detailed metrics are provided in:

- [Baseline benchmark analysis](EXPERIMENT_1_NO_RETRIES_ANALYSIS.md) — raw provider behavior under sustained load
- [Retry benchmark analysis](EXPERIMENT_2_RETRIES_ANALYSIS.md) — production behavior with bounded retries enabled

The most important production results are summarized below.

| Parallelism | Success Rate | P95 Latency | Observation                               |
| ----------- | -----------: | ----------: | ----------------------------------------- |
| 100         |       100.0% |       8.1 s | Stable                                    |
| 200         |       100.0% |       8.1 s | Recommended operating point               |
| 400         |        99.9% |       8.5 s | First isolated throttling                 |
| 800         |        99.7% |      13.5 s | Increased tail latency and sustained 429s |

Comparing the two benchmarks directly shows how much of that degradation retries absorb:

| Metric                     | Baseline Benchmark             | Retry Benchmark                   |
| -------------------------- | ------------------------------ | --------------------------------- |
| Highest concurrency tested | 800                            | 800                               |
| Success rate @ 800         | 99.7%                          | 100%                              |
| Scaling efficiency @ 800   | 70%                            | 98%                               |
| Dominant failure mode      | Transient HTTP 429             | Single transport error            |
| Recommendation             | Characterize provider behavior | Validate production configuration |

## Findings

- **Gemini scales well under sustained load:** latency stayed stable through 400 concurrent requests, and the provider reached every tested level up to 800 simultaneous in-flight requests without the client limiting concurrency.
- **Degradation was gradual:** at 800 concurrency, success rate held at 99.7% with only 22 provider-side 429s out of 11,000+ requests, while tail latency (P95/P99) rose significantly, suggesting provider-side queueing before full saturation.
- **Burst capacity exceeds sustained capacity:** rate limiting didn't appear immediately -- the provider sustained heavy traffic before the first 429s, confirming the value of the sustained-run design over short burst tests.
- **Client resource pressure at 800 concurrency:** the benchmark client itself approached its own limits (CPU ~95%, rising event-loop lag, growing file descriptors), so degradation at this level is likely a mix of provider throttling and client-side pressure, not Vertex AI alone.

---

# Lessons Learned

Several implementation assumptions changed during development:

- **Transport-level failures:** an uncaught `httpx.ConnectError` terminated an early benchmark run. Fixed by classifying transport failures separately from provider failures, persisting partial results, and always writing the manifest before exiting.
- **Vertex quota discovery:** Cloud Console and CLI gave ambiguous quota limits, so empirical measurement via the benchmark itself proved more valuable than trying to infer limits beforehand.

---

# Recommended Production Configuration

Based on the combined results above:

- **Default concurrency:** **200**
- Scale horizontally beyond 400
- Enable bounded exponential backoff with jitter
- Monitor:
  - latency
  - HTTP 429 rate
  - retry frequency
  - client resource utilization

---

# Production Hardening

Before considering the integration fully production-ready, I would perform several additional experiments:

- **Longer sustained testing:** 15–30 minute runs at peak concurrency to check throttling stability over time.
- **Larger benchmark hardware:** isolate provider limits from client-side resource pressure.
- **Thinking mode evaluation:** measure latency/cost tradeoffs of Gemini's reasoning mode.
- **Production telemetry:** instrument latency, retry, and error metrics in production.
