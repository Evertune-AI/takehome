# Gemini 2.5 Flash on Vertex AI — Findings

**Model:** `gemini-2.5-flash` · **Region:** `us-central1` · **Project:** `evertune-tests`

This document covers what the load testing showed, what surprised me about Gemini, the decisions I made and why, and what I'd want to know before this went to production.

---

## 1. Behavior under load

I ran two shapes: a steady-state test at the provider's declared `parallelism()` level, and a ramp test stepping concurrency up to look for a breaking point.

### Steady-state (concurrency=30, 150 requests)

| | |
|---|---|
| Success rate | 150/150 (100%) |
| p50 / p95 / p99 latency | 0.98s / 7.64s / 9.48s |
| Throughput | 8.9 req/s, ~1,020 output tokens/s |

The headline number here is worth highlighting for explanation. **p50 and p95 differ by 8x**: it looks like tail latency where a small percentage of requests are randomly slow, but that's not the case here. Since the input data includes both short and long prompts, it means that request length, rather than tail latency, accounts for the difference.

| Prompt kind | n | p50 | p95 | max |
|---|---|---|---|---|
| Short (factual, single-sentence) | 102 | 0.75s | 1.50s | 1.9s |
| Long (multi-paragraph reasoning/summarization) | 48 | 5.47s | 9.03s | 10.1s |

Short and long prompts behave like two different services. A single blended p95 number is close to meaningless without knowing the traffic mix it was measured against (see the caveat in 3. Decisions and Tradeoffs).

### Ramp test (concurrency 20 → 200, step 20, 40 requests/step, 400 requests total)

I pushed this from 10–100 initially, then to 20–200 after the first pass showed no degradation trend. **I never found a hard breaking point.** Error rate stayed at 0% at every concurrency level tested, all the way to 200 concurrent requests:

```
concurrency |   p50   |   p95   |   p99   |  err%  | req/s
         20 |   1.67  |  10.47  |  28.11  |   0.0  |  1.06
         40 |   0.95  |   8.35  |   9.69  |   0.0  |  4.00
         60 |   0.84  |   7.36  |  10.80  |   0.0  |  3.25
         80 |   0.99  |   7.93  |  10.24  |   0.0  |  3.91
        100 |   1.00  |   7.75  |   8.64  |   0.0  |  4.54
        120 |   0.95  |   6.84  |   9.55  |   0.0  |  3.79
        140 |   0.95  |   7.06  |   9.32  |   0.0  |  3.72
        160 |   0.90  |   7.07  |   7.29  |   0.0  |  5.43
        180 |   1.09  |   7.92  |  29.37  |   0.0  |  0.97
        200 |   1.04  |   7.82  |   9.29  |   0.0  |  4.22
```

This is not evidence that Gemini 2.5 Flash has no ceiling. **I just didn't find a ceiling within the current quota of up to 200 concurrent requests in a ~400-request sample.** An earlier pass (before a retry-logic fix described in Section 3) did surface transient `504`s at concurrency 20/30/40 in a smaller sample, which is the only sign of quota pressure. Characterizing the actual ceiling would need either a higher concurrency ceiling, a sustained load test, or visibility into the project's actual Vertex quota numbers.

---

## 2. Quirks, surprises, and failure modes

### The bimodal latency split is the biggest behavioral quirk

This isn't a load artifact; latency is essentially unchanged from concurrency 20 through 200. Long-prompt p50 sits in a tight 5.0–6.5s band regardless of concurrency; short-prompt p50 sits in a tight 0.7–1.7s band. **Latency here is a function of output length, not system load**, at least up to the concurrency levels tested. For capacity planning, this means the right question isn't "what's Gemini's latency" but "what's our prompt-length mix," because that is what actually determines the outcome.

### A rare but severe silent latency spike

Twice during the wider ramp test (2 out of ~440 total ramp requests, roughly 0.5%), a request succeeded on its **first and only attempt** but took 35.9s and 41.4s respectively — 4-8x the normal long-prompt tail. No error was raised. No retry fired. `attempt_count` on both was 1. I only caught this because I added instrumentation (a stderr warning plus a `slow_single_attempt_count` metric) after noticing similarly-shaped outliers (49.9s, 40.99s) in an earlier ramp run.

This is a silent failure mode: **error-rate monitoring alone would never catch it.** A request that takes 40 seconds instead of 1 looks identical to a fast, successful request in success/failure counts. This is worth flagging for anyone consuming this integration (see Section 4).

### `system_instruction` is a config field, not a chat message: a deviation from the reference pattern

`Together`'s reference implementation folds the system prompt into the `messages` array as a `role="system"` entry, matching the OpenAI-style chat-completions shape. Gemini's SDK works differently: `system_instruction` is a separate field on `GenerateContentConfig` outside the `contents` argument. Anyone porting prompt-construction logic between providers needs to be aware of this difference, not just swap client objects.

### `response.text` can raise, not just return empty

Gemini can return a candidate with no usable text: blocked by safety filters (`finish_reason=SAFETY`), blocked for recitation (the output too closely matches training data, e.g. copyrighted text, so the API withholds it — `finish_reason=RECITATION`), or truncated by `MAX_TOKENS` before producing output. In some of these cases, accessing `response.text` raises rather than returning `None` or an empty string. This needed an explicit `try/except` with a fallback that reports the actual `finish_reason`, rather than letting a content-policy block look identical to a transport failure. This never fired during actual load testing (all responses had valid text), but it's an edge case a production integration needs to handle.

### The SDK's own client-side timeout is unreliable

`google-genai`'s `http_options=types.HttpOptions(timeout=...)` does not reliably bound a request. This is a [documented open issue in the SDK](https://github.com/googleapis/python-genai/issues/911). A load test hung for 30 minutes with zero output and zero errors. The retry loop never triggered because nothing ever raised an exception; the call just never returned. The fix was to wrap the actual API call in `asyncio.wait_for(...)`, which enforces the timeout at the asyncio layer regardless of what the SDK does internally. Without this, a single stuck connection can silently take down effective throughput indefinitely.

### Google's own documented retryable status set is broader than an intuitive first guess

My first pass at `_RETRYABLE_STATUS_CODES` was `{429, 500, 503}`, the "obvious" transient set. A real `504` (Gateway Timeout) showed up during testing and was treated as non-retryable failure under that set, while Google's own [Vertex AI retry-strategy documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/retry-strategy) recommends `{408, 429, 500, 502, 503, 504}`. I updated the set to match. This is a good example of "obvious infra knowledge" being an incomplete substitute for the vendor's actual documented guidance.

---

## 3. Decisions and tradeoffs

**Retry/backoff added.** `Together`'s reference has no retry, timeout, or backoff logic. The policy allows up to 3 retries, exponential backoff with jitter (`2^attempt + random(0,1)` seconds), on `{408, 429, 500, 502, 503, 504}` only. Everything else (auth, bad request, permission errors) fails immediately, since retrying them does not change the outcome.

**Use `asyncio.wait_for` as a backstop over trusting the SDK's own timeout.** Covered in Section 2, this was added after observing the failure mode it prevents. I'd treat "does the SDK's advertised timeout actually work" as a thing to verify empirically for any new SDK integration.

**The retryable-status-code set matches Google's documented list.** Also covered in Section 2. For anything infra-adjacent, it's worth checking the vendor's own retry guidance, even when a reasonable-looking set is easy to write from memory.

**Concurrency model: a fixed-size worker pool pulling from a shared `asyncio.Queue`, not a fixed request-rate injector.** The harness caps concurrency at exactly N in-flight requests by running N worker coroutines, each pulling one item at a time from a shared queue, rather than modeling a Poisson-ish arrival process. This was a deliberate scope reduction that answers the question "what happens at a sustained concurrency of N." This is what `parallelism()`-style capacity planning needs, but it does **not** model bursty real-world traffic arrival patterns. If actual traffic is bursty rather than sustained, this harness under-represents that.

**The 70/30 short/long prompt mix is an unvalidated assumption, not measured traffic.** I don't have access to the project's actual query-length distribution, so I picked a plausible ratio. Every latency percentile in this document is conditional on that assumed mix. If real traffic skews longer, the blended p95/p99 numbers reported here would be meaningfully worse in practice.

**What I didn't build:** a circuit breaker, structured metrics export (this harness prints to stdout/writes JSON only), or a fallback provider. All three are natural next steps (see Section 4).

---

## 4. What I'd want before this went to production

- **Real traffic data to calibrate the prompt-length mix.** The data in this report is conditional on an assumed 70/30 short/long split. That number should come from the project's actual logs before treating these latency numbers as representative.

- **p99/tail-latency alerting, not just error-rate alerting.** The most concerning failure mode found in testing (Section 2) is a latency spike that never raises an error. Any production monitoring built around error rate alone would be blind to it.

- **A higher-concurrency or longer-duration test to find the actual ceiling.** I pushed to 200 concurrent requests without finding sustained degradation. That's good news but an incomplete picture; either quota is high enough not to matter at real scale, or the load hasn't reached breaking point.

- **Clarity on whether the occasional 30-45s single-attempt latency spike is a known Gemini characteristic or specific to this account/region/quota tier.** I'm not sure whether this is a general issue or if it comes from this project's specific quota configuration. I would need further data or a consult with Google/Vertex support.

- **A circuit breaker for sustained failure, on top of the existing per-request retry.** Current retry logic handles transient per-request errors well, but it doesn't know to stop trying after a certain threshold, e.g. "the last 50 requests in a row failed, stop hammering the API." At production scale, that limit should be implemented.

- **Structured, ongoing logging/metrics, not a one-off JSON dump.** This harness prints to stdout and optionally writes one JSON file after a run finishes. This is fine for manually reviewing a single load test, but not a production observability capability. In production, I would want every request's latency/success/error streamed continuously to something queryable and alertable (Prometheus, Cloud Monitoring, Datadog, Grafana etc.).

- **A fallback provider path.** `Gemini` and `Together` are two independent providers implementing the same interface, but nothing routes between them. If Gemini has a regional outage or sustained rate-limiting, there's currently no automatic way to fall back to another provider. A caller depending on this integration would fail until Gemini recovers.