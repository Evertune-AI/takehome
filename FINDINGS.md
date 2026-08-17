# Gemini 2.5 Flash on Vertex AI: Findings

## Executive summary

The Gemini 2.5 Flash integration worked correctly through the stable Vertex AI `v1` API and returned the text and token metadata required by the existing `LLM` interface. Typical latency for the tested short-answer workload was approximately one second.

The integration remained functionally reliable as concurrency increased, but pay-as-you-go capacity was variable. Repeated concurrency-5 tests produced occasional `429 RESOURCE_EXHAUSTED` responses and rare 6–9 second responses. Concurrency 10 did not improve throughput over the best concurrency-5 run and produced materially worse tail latency.

I reduced the provider's default parallelism from 10 to 5. Five is a throughput-oriented starting point, not a guaranteed production capacity. A production deployment should combine bounded retries, monitoring, and adaptive concurrency with an explicit service-level objective.

## Integration design

The provider uses the [Google Gen AI SDK](https://googleapis.github.io/python-genai/) with:

- `vertexai=True` to select Vertex AI rather than the Gemini Developer API.
- An explicit Google Cloud project and region.
- `HttpOptions(api_version="v1")` to select the stable API.
- The asynchronous `client.aio.models.generate_content` interface.
- A configurable model, defaulting to `gemini-2.5-flash`.
- Optional thinking-budget and maximum-output-token controls.
- Separate visible-output and thinking-token accounting.

Successful Google responses are translated into the provider-neutral `LLM.SimpleResponse` object. Responses without usable text raise `GeminiResponseError`, which retains every candidate finish reason/message and the prompt block reason/message. Missing usage metadata raises a separate `GeminiUsageMetadataError` instead of silently inventing token counts.

The client can be injected for offline tests. This keeps unit tests deterministic and prevents test execution from requiring credentials, network access, or billable model calls.

## Workload and methodology

The measured workload contained five short technical questions. A system instruction requested accurate answers in no more than three sentences. All measured runs used:

- Region: `us-central1`.
- Model: `gemini-2.5-flash`.
- Temperature: `0.2`.
- Thinking budget: `0` (thinking disabled).
- Maximum output: `256` tokens.
- Per-attempt timeout: `30` seconds.
- Closed-loop workers: each worker sent its next request only after its previous request completed.

Thinking was disabled to create a bounded, reproducible short-answer throughput baseline. These results must not be generalized to dynamic-thinking, long-context, multimodal, streaming, tool-calling, or long-output workloads.

A separate sequential comparison used dynamic thinking (`thinking_budget=-1`). The first comparison retained the same 256-token limit to isolate the effect of thinking; a follow-up used 512 tokens after the shared-budget interaction became clear.

Warm-up calls ran before the measured phase. Later report versions retain warm-up latency and token consumption separately, so warm-ups do not distort measured throughput while their billable usage remains visible.

The harness records:

- Successful, failed, and all-attempt latency distributions.
- Attempted and successful request throughput.
- Input and output token totals and rates.
- Thinking-token and combined generated-token totals and rates.
- Per-request start offsets, latency, prompt identity, and output size.
- Optional answer text for this nonsensitive synthetic workload.
- Structured Gemini finish/block diagnostics.
- Structured API error code/status.
- Logical requests, physical attempts, retries, recovered errors, and backoff delay.

## Measured results

The main raw, thinking-disabled runs were:

| Concurrency | Requests | Success | Successful req/s | p50 | p95 | p99 | Max | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 10 | 100% | 0.952 | 1.028s | 1.332s | 1.332s | 1.332s | Sequential calibration |
| 2 | 30 | 100% | 2.063 | 0.986s | 1.223s | 1.226s | 1.226s | Clean low-concurrency run |
| 5 | 50 | 100% | 4.064 | 0.940s | 1.270s | 1.485s | 1.485s | Best observed throughput |
| 10 | 100 | 100% | 3.731 | 0.938s | 1.331s | 7.499s | 8.475s | Lower throughput, severe tail |
| 5 | 100 | 99% | 3.347 | 0.920s | 1.520s | 8.133s | 8.133s | One 429 |
| 5 | 100 | 99% | 3.002 | 1.022s | 1.521s | 7.880s | 7.880s | Paired raw run; one 429 |

The ten-request calibration is too small for a meaningful p95 or p99; nearest-rank p95 and p99 both select its slowest observation. The 100-request runs provide more useful, though still time-window-specific, tail measurements.

The best concurrency-5 run nearly doubled concurrency-2 throughput without degrading latency. Increasing concurrency to 10 did not increase throughput: successful requests per second fell from 4.064 to 3.731, output-token throughput fell, and p99 latency rose to 7.499 seconds.

Repeating concurrency 5 was important. Two later 100-request runs each returned one 429 and contained multiple 6–9 second observations. This demonstrated that the first clean concurrency-5 result did not describe all service conditions.

## Failure modes and model behavior

### Dynamic Shared Quota

The repeated live failure was:

```text
429 RESOURCE_EXHAUSTED: Resource exhausted. Please try again later.
```

Vertex AI pay-as-you-go Gemini capacity uses Dynamic Shared Quota, so a 429 describes availability in a shared model/region pool at that time. It is not evidence of a permanent fixed request-per-minute limit. Google's [429 guidance](https://cloud.google.com/vertex-ai/generative-ai/docs/error-code-429) documents shared-capacity exhaustion and recommends truncated exponential backoff for pay-as-you-go traffic.

The harness now retains code `429` and status `RESOURCE_EXHAUSTED` as structured fields rather than relying on message parsing.

### Tail latency

Median latency remained near one second while rare calls took 6–9 seconds. Several slow calls produced ordinary 60–110 token responses, so output length alone did not explain them. Service-side queueing or temporary shared-capacity contention is plausible, but the client-side measurements cannot prove an internal cause.

### Output variability

With temperature `0.2`, repeated prompts were semantically consistent and sometimes identical. Output length still varied. The numbered-list prompt was consistently the longest, reaching 141 output tokens in one run.

The model generally followed the three-sentence instruction. For the prompt requesting three signals, it often emitted an introductory sentence plus three numbered items. That is arguably four textual units, illustrating that natural-language length constraints are guidance rather than strict schemas.

No measured response reached the 256-token limit, and the benign workload produced no observed safety block.

### Dynamic thinking and output limits

Dynamic thinking materially changed latency, throughput, cost, and answer usability. Google's [thinking documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/thinking) describes the model control and confirms that a zero budget disables thinking for supported models.

| Configuration | Usable responses | Successful req/s | p50 | p95 | Avg visible output | Avg thinking |
|---|---:|---:|---:|---:|---:|---:|
| Thinking disabled, 256-token limit | 10/10 | 0.952 | 1.028s | 1.332s | 83.4 | 0 |
| Dynamic thinking, 256-token limit | 10/10 by the old text-only check | 0.498 | 1.966s | 2.288s | 21.7 | 228.1 |
| Dynamic thinking, 512-token limit | 9/10 | 0.350 | 2.252s | 3.174s | 70.0 | 245.8 |

The 256-token dynamic run spent 2,281 measured tokens on thinking and only 217 on visible output. Nine answers were visibly truncated, often mid-sentence. The provider previously accepted any nonempty text, so that exploratory report counted them as successes.

This exposed an integration bug: partial text with finish reason `MAX_TOKENS` is not a usable answer. The provider now accepts only normal `STOP` outcomes and raises `GeminiResponseError` for explicit non-STOP finish reasons while preserving the reason and message.

With a 512-token limit, nine answers were complete and useful. One response still ended with `MAX_TOKENS` and was correctly rejected. Successful responses averaged 245.8 thinking tokens and 70 visible tokens; thinking represented about 77.8% of their generated tokens. Median latency was about 2.19 times the thinking-disabled baseline, and usable sequential throughput was about 63% lower.

The lesson is not simply that thinking is slower. Thinking and visible output competed for the configured generation budget in this workload. A production configuration must size the output limit for both, record thought usage separately, and reject truncated candidates rather than returning partial text as success.

## Retry experiment

The raw half of a closely timed concurrency-5 pair produced 99 successes and one structured 429. The retry-configured half allowed two retries for 429/5xx errors and achieved 100 successes, but it encountered no retryable error and therefore performed zero retries.

It would be incorrect to claim that retries caused the higher success rate. Service conditions differed between the sequential runs. The retry-configured run actually had worse service latency—p95 6.471 seconds and p99 8.498 seconds—even though no application backoff occurred.

Retry correctness is verified deterministically offline:

- 429 and 5xx responses are retryable.
- Ordinary 4xx responses are not retried.
- Exponential backoff uses full jitter.
- Every physical attempt and retry delay is recorded.
- Recovered upstream failures remain visible after logical success.
- Raw behavior remains the default with zero retries.

Timeouts are not automatically retried. A client timeout does not prove the server stopped work; retrying could duplicate computation or billing. A production timeout-retry policy should define both a per-attempt timeout and a hard total deadline.

## Cost

At the published [Gemini 2.5 Flash GA pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) used during the exercise—`$0.30` per million text input tokens and `$2.50` per million response-and-reasoning output tokens—representative stages cost approximately:

- Concurrency-5, 50 measured requests plus warm-ups: `$0.0106`.
- Concurrency-10, 100 measured requests plus warm-ups: `$0.0206`.
- Paired raw/retry concurrency-5 experiment: `$0.0400` total.
- Dynamic thinking with a 256-token limit: approximately `$0.0076`.
- Dynamic thinking with a 512-token limit: at least `$0.0090`; one rejected response's usage was not retained by that report schema.

These are estimates derived from returned token metadata. Some failed calls do not supply usage metadata; any consumption not reported by the API is excluded.

## Decisions and tradeoffs

### Default parallelism

The original default of 10 is not supported by the measurements. It reduced throughput relative to the best concurrency-5 run and introduced severe tail latency. The default is therefore 5, while `VERTEX_PARALLELISM` remains configurable.

Concurrency 2 is the most conservative clean observation, but it was tested with only 30 measured requests. Choosing 2 as a universal limit would overfit a small sample and leave substantial observed throughput unused.

### Closed-loop load generation

The harness uses fixed concurrent workers. This bounds cost and is appropriate for finding an operating point. It does not model an open-loop arrival rate where new traffic continues regardless of current latency. Open-loop testing would be a useful production follow-up but can create an uncontrolled backlog when the service slows.

### No unconditional provider retries

Retries are an explicit harness policy rather than hidden inside the Gemini adapter. This preserves raw upstream failure measurements and allows user-visible reliability to be compared with provider reliability. A production application could apply the same policy in a service layer.

### Answer capture is opt-in

The harness always records answer length but stores answer text only with `--include-answers`. This permits qualitative review of synthetic prompts without making sensitive production content persistent by default.

## Limitations and validity

These experiments validate the integration and provide an evidence-based operating point for the tested conditions. They do not establish a universal production-capacity guarantee or service-level agreement.

- **Workload:** The five synthetic prompts represent short, non-streaming text answers. They do not reproduce a production distribution of prompt lengths, output lengths, or task complexity.
- **Sample size:** Individual runs contained 10–100 measured requests. This was enough to reveal throttling and long-tail behavior, but high-percentile estimates remain sensitive to a small number of observations.
- **Traffic model:** Closed-loop workers bound in-flight calls and cost. They do not model open-loop arrivals, bursts, a sustained soak test, or backlog growth during a slowdown.
- **Environment:** Measurements came from one client process, Google Cloud project, model, region, and limited set of time windows. Pay-as-you-go shared capacity can vary across time, projects, and locations.
- **Feature coverage:** The main concurrency sweep disabled thinking and did not exercise streaming, multimodal inputs, tool calling, long context, or long output. Those modes require separate quality, latency, and capacity evaluation.

## Production recommendations

Before production sign-off, I would:

1. Define latency, availability, and cost service-level objectives using the real workload.
2. Repeat time-separated tests with production-like prompt and output-length distributions.
3. Test dynamic thinking separately; do not combine it with the thinking-disabled baseline.
4. Add monitoring for p50/p95/p99 latency, token rates, 429s, 5xx responses, retries, and retry exhaustion.
5. Use bounded exponential-backoff retries with jitter for 429/5xx responses while preserving raw error telemetry.
6. Add adaptive concurrency that reduces pressure when throttling or tail latency increases.
7. Evaluate [Provisioned Throughput](https://cloud.google.com/vertex-ai/generative-ai/docs/provisioned-throughput/overview) if predictable latency/capacity is a business requirement.
8. Establish a total request deadline before considering timeout retries.
9. Verify behavior in every production region and with pinned model versions where reproducibility matters.
10. Avoid storing prompts or answers unless data classification and retention policy explicitly permit it.

## Reproduction

The load harness exposes all relevant controls through `load_test.py --help`. A representative raw run is:

```bash
GOOGLE_CLOUD_QUOTA_PROJECT="$GOOGLE_CLOUD_PROJECT" \
python load_test.py \
  --project "$GOOGLE_CLOUD_PROJECT" \
  --location us-central1 \
  --model gemini-2.5-flash \
  --thinking-budget 0 \
  --max-output-tokens 256 \
  --requests 100 \
  --concurrency 5 \
  --timeout-seconds 30 \
  --warmup-requests 3 \
  --max-retries 0 \
  --output results/example.json
```

To test the bounded retry policy, add:

```bash
--max-retries 2 \
--retry-base-delay-seconds 0.5 \
--retry-max-delay-seconds 8
```

The JSON reports contain the exact configuration and raw per-request measurements needed for follow-up analysis.

## Evidence artifacts

The curated, project-redacted reports and a description of why each was selected are available in [`results/README.md`](results/README.md). The selection includes the sequential baseline, concurrency sweep, repeated 429 evidence, and paired raw/retry experiment.

## Official references

- [Gemini API in Vertex AI quickstart](https://cloud.google.com/vertex-ai/generative-ai/docs/start/quickstart): Vertex setup, authentication, environment, and SDK usage.
- [Google Gen AI Python SDK reference](https://googleapis.github.io/python-genai/): client construction, asynchronous APIs, request configuration, and response types.
- [Thinking](https://cloud.google.com/vertex-ai/generative-ai/docs/thinking): thinking controls and supported configurations.
- [Vertex AI error code 429](https://cloud.google.com/vertex-ai/generative-ai/docs/error-code-429): shared-capacity failure meaning, retry guidance, traffic smoothing, and Provisioned Throughput.
- [Vertex AI generative AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing): the token prices used for the cost estimates.
- [Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc): local and production credential setup for Google client libraries.

These references were accessed on August 16, 2026. Pricing, model availability, and operational guidance can change, so they should be checked again before reproducing the experiment or making a production decision.
