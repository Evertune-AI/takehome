# Takehome findings

## Load Test Results

Did a load test to see what the API can handle. The two main variables were prompt size and parallelism, so tested out a grid of values to see how the system reacts.

**Small prompts (~25 tokens)** — most representative of production workload based on conversation with Andrew Long (inputs capped at 250 chars):

| Concurrency | RPS   | p50 (ms) | p99 (ms) | Error % |
|-------------|-------|----------|----------|---------|
| 1           | 1.81  | 523      | 981      | 0%      |
| 10          | 15.48 | 500      | 851      | 0%      |
| 25          | 26.11 | 559      | 808      | 0%      |
| 50          | 33.11 | 559      | 852      | 0%      |
| 200         | 59.61 | 517      | 794      | 0%      |
| 500         | 49.09 | 1,113    | 1,561    | 0%      |

**Medium prompts (~2,500 output tokens):** Throughput scales to about 2,000 tok/s at parallelism of 25, then plateaus, presumably due to quota.

**Large prompts (~6,400 output tokens):** At parallelism of 50, throughput decreases slightly vs 25 (1,557 vs 1,744 tok/s), again seems to be the quota plateau.

Conclusion: with 250-char inputs, we're RPM-bound for short outputs and token quota bound for long outputs.

## Notes for things to consider for future iterations

- Thinking tokens are billed separately for Gemini 2.5 Flash. It reasons internally before responding and returns the thinking token count, but `SimpleResponse` reports `prompt_token_count` and `candidates_token_count` only; thinking tokens should be logged in production for cost tracking. I'm not sure how we want to factor this in so I left it out for now. We could add it to SimpleResponse or allow each model to return a different response type.
- No rate limit errors observed, just increased latency. Even at 500 concurrent, zero 429s. Traffic seems to get absorbed silently rather than failing fast. This is trickier for our system to handle gracefully because we need to monitor the increase in latency instead of getting clearer feedback, and we're forced to manage many outstanding requests. Need to be careful to manage this on our side.
- Empty input is a 400, not a graceful fallback. Matches Together's behavior, need to add input validation upstream since this is likely not a case we want this system to handle.
- Uncapped output can be really high. Without `max_output_tokens`, the model generated 6k+ tokens per response. Defaulted to 8,192 as a safety cap, but need to decide how this should be kept similar across models, which depends on our ideal cost per query.

## Decisions

Error handling: Added a shared hierarchy of error classes that both Together and Gemini (and other future integrations) use so that the shared logic does not need to handle integration specific information. Both providers translate vendor exceptions into a shared hierarchy (`LLMRateLimitError`, `LLMServerError`, `LLMInvalidRequestError`, `LLMAuthenticationError`).

Retry: Added retry of transient errors (`LLMRateLimitError`, `LLMServerError`) with exponential backoff + jitter for both integrations. Decided to have the retry live in the provider because the workload is batch-oriented — daily refreshes and queued reports usually have long latency budgets, so retrying a transient 503 is much cheaper than failing and re-queuing in the upstream system. Non-retryable errors fail immediately. Callers can set `max_retries=0` for fail-fast behavior.

`max_output_tokens=8192`: Inputs are capped at 250 chars, so cost risk is entirely on the output side. As discussed above, 8,192 prevents runaway generation while being generous enough for detailed reports. Configurable via constructor.

`parallelism()=200`: Nothing in this repo calls `parallelism()` — I'm assuming an upstream queue/orchestration layer uses it as a concurrency cap. Load tests showed 500 concurrent with zero errors; 200 is conservative. With short inputs at 200-way parallelism, 1,000 reports complete in ~2.5s. We are anyways hitting limits with the throughput quota so bumping up parallelism does not help. This may need to be updated as we adjust quotas by doing this same study again.

## What I would do next

Most of this depends on how exactly this fits into the surrounding logic. I don't know how the batch workload orchestration works, but there is significant coupling between that layer and this one so they should be developed together. In particular, I would want to look into issues for the following with the batch workloads and any changes required to both layers in order to properly handle them:
- tuning the parallelism and other settings across integrations
- making token/cost logging comparable across integrations
- spreading requests across the different integrations so maximize overall throughput subject to all of the different integration specific quotas
And the following for the on demand workloads:
- cross-customer fairness (throughput is allocated fairly so that one customer doesn't prevent another from doing analysis)
And in general:
- how should we tune prompts (especially the system prompts) across integrations to get useful and equivalent information from all models?

