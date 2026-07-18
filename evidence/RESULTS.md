# Results

## The Gemini LLM Class

Overall the structure of the Together class mapped pretty well to Gemini. The main issue: it's unclear if the Gemini `candidates_token_count` field is what we're looking for as output, or if that's only a piece of it. As far as I can tell, it seems like we need candidates and thinking tokens to get the total output tokens. I included both.

I initially used the Interactions API, but found that Vertex doesn't yet support it. This took some time to debug though. The error message was misleading, something about not allowing the Gemini 2.5 flash model. Once I determined the Interactions API was not yet supported, I used the GenerateContent API instead.

## Production-scale testing & experimentation

### Findings

- Short discovery requests had approximately 11-12s baseline latency. Throughput could be improved up until concurrency level 100; after that, throughput stabilized and latency degraded
- Adding a request timeout affected reliability (as expected). At 15s timeout, the discovery requests had a 99.7% success rate, while at 12s, it was 84.7%
- Different prompts had different latency distributions, but concurrency level 100 was at least not a detrimental choice for the brand analysis and campaign workflows. The report generation had a 100% failure due to timeout, which was expected (originally a 260s latency, and the timeout was 30s)
- Prompt size alone didn't predict latency; it was more closely tied to the amount of thinking required and the amount of output requested
- A mixed workload at concurrency 75 had a 97.99% success rate overall, but all of the failures except one came from a single category: output-heavy reporting
- Temperature 0 produced highly repeatable answers and stable latency. It did not show evidence of full response caching on the provider side (this surprised me)
- For the report prompt at concurrency 1, uncapped output took roughly 260s. With a 256-token output cap and thinking disabled, p95 fell to 2.5s; 1,024-token configurations were roughly 8–8.5s; 2,048 output / 1,024 thinking was 14.5s. However, this came at the cost of truncated results

### What I would want to further test before production

- Test how temperature affects latency and concurrency results, if at all
- Further tinker with the "sweet spot" of concurrency/request timeout length for different workloads
- Further tinker with output & thinking budget, or limits/validation on prompts
- Stress test with prompts that are borderline malicious, designed to cause the model to exceed its token limit or otherwise cause errors
- Test with prompts that are asking for the same thing in different words, or prompts that are almost identical but have a unique timestamp or identifier in them
- Test within a more production-ready system (or build it): retries/backoff, prompt validation, reporting, a wider variety of prompt types and topics, etc.
- Test over a longer period of time

Some in-product considerations -

- Are we able to separate those on the product side, so that we can customize the concurrency and timeout for each workload?
- For long-running requests, increase the timeout but also use an async flow that notifies the user when the request is complete, rather than waiting
