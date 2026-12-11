# Evertune Take-home Exercise: Adding an LLM Provider

This repo contains a small sample of our LLM vendor integration. We'd like you to add support for a model accessed through [OpenRouter](https://openrouter.ai/docs/quickstart) and report back on your findings.

# Setup

Develop and run the exercise locally. We will provide your individual OpenRouter API key; no GCP account, cloud deployment, or personal payment method is required.

- API base URL: `https://openrouter.ai/api/v1`
- Authentication: your supplied key as a Bearer token. Keep it in an environment variable such as `OPENROUTER_API_KEY`, not in source control, logs, or your submission.
- Inference allowance: **$50 total across all available models**, with no automatic reset. Contact us if access fails or you need more allowance; don't spend your own money.

Available models:

| Model | OpenRouter model ID |
| --- | --- |
| Google Gemini 3.8 Flash | `google/gemini-3.8-flash` |
| OpenAI GPT-5.4 Mini | `openai/gpt-5.4-mini` |
| Anthropic Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` |

The key is restricted to these models and approved providers. The existing Together provider is a reference; no Together key is needed. Use synthetic or public inputs, not confidential or customer data.

# What to build

Implement a model from the list above as a provider in this system, and investigate how the integration behaves under realistic load. We care about both halves of that sentence: a working integration *and* the evidence you'd want before pointing real traffic at it.

How you structure the code is up to you — the existing providers are a reference, not a template. If something about your chosen model or API doesn't fit those patterns, deviate and tell us why.

For the scale half: design and run whatever load tests, harnesses, or experiments you'd want to see before signing off on this for production, within the supplied allowance. Show us the numbers, the failure modes you uncovered, and the headroom (or lack thereof) you found. Be clear about what your experiments do and don't establish.

# Deliverables

We're less interested in a "completed checklist" and more interested in what you learned. In your write-up, we'd like to see:

- How the integration behaves under realistic load. Pick a workload, run it, and tell us what you observed.
- Anything you discovered about this model — quirks, failure modes, parameters that mattered, things that surprised you compared to other LLMs you've used.
- Decisions you made and the tradeoffs behind them. If you tried something that didn't work, that's worth including too.
- What you'd want to do next if this were going to production, and what you'd want to know before getting there.
