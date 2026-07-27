# Testing other models and other vendors

This harness measures a *provider*, not Gemini specifically. This document is
how you point it somewhere else, and — more usefully — which of the findings in
[FINDINGS.md](FINDINGS.md) are properties of Gemini versus properties of
reasoning models in general.

Writing it also served as a check on the abstraction: if `Usage`, `Completion`
and `CompletionRequest` only fit Gemini, they are not an abstraction, they are
Gemini with extra steps. Where the fit is imperfect, that is called out below
rather than papered over.

---

## 1. A different Gemini model

Already supported — no code change.

```bash
GEMINI_MODEL=gemini-2.5-pro ./venv/bin/python -m bench.run --experiment warmsweep --confirm
./venv/bin/python -m bench.run --experiment thinking2 --model gemini-2.5-flash-lite --confirm
```

Two things to add before trusting the output:

- **Add the model to `bench/pricing.py`.** `pricing_for()` falls back to Flash
  rates for unknown models, so an unlisted model produces a confident and wrong
  cost number. It matches on prefix, so `gemini-2.5-pro-002` resolves from a
  `gemini-2.5-pro` entry.
- **Check whether thinking can be disabled.** `thinking_budget=0` works on 2.5
  Flash. Pro-tier reasoning models generally enforce a *minimum* budget, in
  which case the `think2-0` arm is not reachable and the ablation needs a
  different floor. `tests/test_live_smoke.py::test_thinking_disabled_spends_no_reasoning_tokens`
  will fail loudly, which is the intended behaviour.

## 2. Another vendor

`llm/together.py` already demonstrates the interface holds for a second vendor
with a different request shape. A new provider is one file implementing two
methods:

```python
class MyProvider(LLM):
    def __init__(self, *, limiter=None, retry_policy=None, client=None):
        super().__init__(limiter or StaticLimiter(32))
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = client or VendorSDK()

    async def complete(self, request: CompletionRequest) -> Completion:
        async def attempt():
            try:
                return await self._client.generate(...)
            except Exception as exc:
                raise _classify(exc) from exc  # -> RetryableError | TerminalError

        async with self._limiter.slot():
            response, attempts = await with_retries(
                attempt,
                self._retry_policy,
                on_retryable=lambda _e: self._limiter.on_throttle(),
                on_success=self._limiter.on_success,
            )
        return Completion(...)  # map usage, finish_reason, served model

    async def aclose(self) -> None: ...
```

Everything else — both drive modes, the client probe, dual-metric analysis,
cost gating, charts — works unchanged, because none of it imports a vendor SDK.
Register the provider in `bench/run.py::_make_provider` and it is a CLI flag.

The two rules that matter, learned the hard way here:

1. **`Usage.output_tokens` must be everything billed at the output rate**,
   including reasoning. Every vendor reports reasoning in a separate counter,
   and every vendor bills it as output. Summing is what makes cost correct;
   `reasoning_tokens` carries the breakdown.
2. **Disable the SDK's own retries.** Most vendor SDKs retry 429/5xx by
   default or near-default. Leaving that on hides throttling below your
   instrumentation and produces a load test that reports a near-zero error rate
   while the backend sheds load.

---

## 3. What maps cleanly, and what doesn't

| Concept | Vertex Gemini | OpenAI | Anthropic | Local (Ollama / vLLM) |
| --- | --- | --- | --- | --- |
| System prompt | `config.system_instruction` | `developer`/`system` message | top-level `system=` param | `system` message |
| Reasoning control | `thinking_budget` (tokens) | `reasoning_effort` (**categorical**) | `thinking.budget_tokens` | usually none |
| Reasoning tokens | `usage.thoughts_token_count` | `completion_tokens_details.reasoning_tokens` | included in `output_tokens` | n/a |
| Output cap | `max_output_tokens` | `max_completion_tokens` | `max_tokens` | `num_predict` |
| **Cap includes reasoning?** | **Yes** | No (separate) | **Yes** | n/a |
| Truncation signal | `finish_reason=MAX_TOKENS` | `finish_reason=length` | `stop_reason=max_tokens` | `done_reason=length` |
| Content block | `finish_reason=SAFETY` (HTTP 200) | `finish_reason=content_filter` | `stop_reason=refusal` | none |
| Throttling | 429, dynamic shared quota | 429 + `Retry-After` + rate headers | 429 + `retry-after` | none — GPU-bound |
| Served model | `response.model_version` | `response.model` | `response.model` | `response.model` |
| Serving tier | `usage.traffic_type` | service tier (header) | none | n/a |

### Where the abstraction fits well

`Usage`, `FinishReason`, and the retryable/terminal split map onto all four with
no loss. `Completion.answer: str | None` is if anything *more* necessary
elsewhere: OpenAI `content_filter` and Anthropic `refusal` are the same
HTTP-200-with-no-answer shape as Gemini's safety block.

### Where it is lossy, honestly

**`CompletionRequest.reasoning_tokens` is an integer, and OpenAI's control is
categorical.** Gemini and Anthropic both take a token budget, so the field is a
direct pass-through for two of three vendors. An OpenAI provider has to bucket
it — say `<1024 → "low"`, `<4096 → "medium"`, else `"high"` — which is lossy and
means an ablation sweeping the budget finely would produce steps rather than a
curve. The alternative was a vendor-neutral `ReasoningEffort` enum, which is
lossy in the other direction: it cannot express "exactly 512 tokens", and the
whole thinking finding here depends on a numeric budget. Given that Gemini
also now offers `ThinkingConfig.thinking_level` (`MINIMAL|LOW|MEDIUM|HIGH`), the
right long-term shape is probably a union of the two, with providers rejecting
the form they cannot honour. Today it is an int, and OpenAI would be the
provider that has to compromise.

**`ServingTier` is Vertex-specific.** OpenAI has service tiers but does not
report the serving tier per response the way `traffic_type` does; Anthropic and
local models have no equivalent. It degrades to `UNKNOWN`, which is correct but
means one of the more useful Gemini findings has no analogue elsewhere.

---

## 4. Which findings should transfer, and which should not

This is the part worth arguing about in review.

**Should transfer — these are reasoning-model properties, not Gemini quirks:**

- *Latency is dominated by reasoning-token count.* The mechanism is
  autoregressive generation of tokens the user never sees. Any thinking model
  should show a strong within-condition correlation; only the slope
  (~6.4s/1k here) is model-specific.
- *Streaming cannot hide reasoning latency.* Thinking happens before the first
  visible token by construction, so TTFT collapses toward total latency
  wherever reasoning is enabled.
- *Reasoning bills at the output rate and is reported separately*, so naive
  token accounting under-reports the bill.
- *The output cap includes reasoning* — **on Anthropic too**, where `max_tokens`
  covers thinking plus visible output exactly as Gemini's does. The 98%-
  truncation failure reproduces there with the same misconfiguration
  (`budget_tokens` at or near `max_tokens`). On OpenAI the caps are separate, so
  this specific failure should *not* reproduce — which makes OpenAI the useful
  control case for testing whether that finding is really about the parameter
  collision or about something else.

**Should not transfer — these are Vertex-specific:**

- *Dynamic shared quota with no published per-project limit.* OpenAI and
  Anthropic publish per-key rate limits and return them in response headers, so
  capacity is knowable in advance rather than something you have to measure and
  timestamp. The claim "a DSQ throughput number without a timestamp is
  meaningless" is a statement about Vertex's model, not about LLM APIs.
- *The specific throughput numbers.* 3,074 rpm says nothing about any other
  vendor, or about Vertex on another day.
- *`traffic_type` as a way to verify which capacity pool served you.*

**Genuinely unknown, and worth running:**

- Whether the ~2.4% slow tail in the first sweep reproduces against a vendor
  with a published rate limit would help settle the cause I could not isolate
  (connection warmth versus time-varying backend), because it removes DSQ from
  the picture entirely.
- A local model via vLLM removes the network and the quota system together, so
  any tail that survives is generation-side. That is the cleanest control
  available for the tail question, and it costs nothing to run.

---

## 5. Suggested order

If the goal is to learn the most per unit of effort:

1. **Local model via Ollama or vLLM** — free, no quota, no network. Validates
   that the harness is not secretly Vertex-shaped, and gives a control for the
   tail question.
2. **Anthropic** — closest parameter model to Gemini (token budget, cap
   includes thinking), so it directly tests whether the thinking findings
   generalise or are Gemini-specific.
3. **OpenAI** — the useful *contrast*: categorical reasoning control and
   separate caps, which should break the truncation finding and force the
   `reasoning_tokens` field to prove whether it is a real abstraction or a
   Gemini field with a generic name.
