# AGENTS.md

## Project overview

This is the Evertune take-home exercise. The repo contains a minimal sample of Evertune's LLM vendor integration layer. The stated goal (see `README.md`) is to add **Gemini 2.5 Flash on Google Vertex** as a new provider and to prove it holds up at production scale (load tests, failure modes, headroom — documented in a write-up).

There is no application entry point, CLI, web server, or packaging here — it is a small library-style codebase defining an abstract `LLM` interface plus vendor implementations.

## Repository layout

- `README.md` — the exercise brief: what to build, deliverables, setup notes.
- `WRITEUP.md` — the exercise deliverable: load-test methodology, findings, decisions, open questions, next steps.
- `requirements.txt` — the only dependency manifest (pinned: `together==2.12.0`, `pytest-asyncio==1.3.0`, `google-genai==2.17.0`). There is no `pyproject.toml`, `setup.py`, lockfile, or virtualenv checked in.
- `.gitignore` — a broad stock Python `.gitignore` (virtualenvs, `.env`, `.secrets`, caches, etc.).
- `llm/` — the provider library package:
  - `llm/llm.py` — abstract `LLM` base class with a nested `SimpleResponse` dataclass (`answer`, `input_tokens`, `output_tokens`). Implementers override `ask_generic_question(system_prompt, question, temperature)` (async) and `parallelism()`.
  - `llm/together.py` — `Together(LLM)`. Uses `AsyncTogether` from the `together` SDK; reads `TOGETHER_API_KEY` and `TOGETHER_MODEL` from environment variables; returns token usage from the response; `parallelism()` returns `100`.
  - `llm/gemini.py` — `Gemini(LLM)`, Gemini 2.5 Flash on Vertex AI via the `google-genai` SDK (async). ADC auth (no API key); env config: `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `global`; pin e.g. `us-central1` if regional processing is required), `GEMINI_MODEL`, `GEMINI_PARALLELISM`, `GEMINI_REQUEST_TIMEOUT_S`. Constructs a custom `httpx.AsyncClient` with a connection pool derived from `parallelism()` at 2.5× — the SDK default (100) caps a client at ~12 rps for this workload; see `WRITEUP.md`.
  - `llm/__init__.py` — re-exports `LLM`, `Together`, and `Gemini`.
- `tests/` — pytest (pytest-asyncio style). `tests/test_gemini.py` is a live smoke test against Vertex; it skips unless `GOOGLE_CLOUD_PROJECT` is set.
- `loadtest/` — experiment tooling, deliberately separate from the library: `harness.py` (open-loop step-ramp load generator with error-rate and latency stop conditions; writes per-request JSONL) and `candidates_probe.py` (multi-candidate throughput probe using the SDK directly).
- `results/` — raw JSONL output from load runs (not source; safe to regenerate).

## Build, setup, and test

- Python 3 with `asyncio`; no build step, no packaging config. Developed on Python 3.14 (Homebrew); the venv is `.venv/` (gitignored — recreate per machine, never repair after a Python upgrade).
- Install: `pip install -r requirements.txt` (preferably inside a virtualenv).
- Tests are async pytest (pytest-asyncio style). Run the live smoke test with credentials present:
  `GOOGLE_CLOUD_PROJECT=evertune-tests GOOGLE_CLOUD_LOCATION=us-central1 .venv/bin/python -m pytest tests/`
- Load harness (from repo root, costs real money — see `WRITEUP.md` for scale):
  `GOOGLE_CLOUD_PROJECT=evertune-tests .venv/bin/python -u -m loadtest.harness --steps 1,2,5,10 --step-duration 60 --output results/run.jsonl`
- Lint/format/type-check: none configured (`pyrefly.toml` exists only to point the IDE's Pyrefly at `.venv`).
- Runtime credentials are environment variables (e.g. `TOGETHER_API_KEY`, `TOGETHER_MODEL`). The Gemini provider uses Google ADC: locally `gcloud auth application-default login`; in production an attached service account with `roles/aiplatform.user`.

## Code conventions

- Single-letter package `llm` with one class per file; providers subclass `LLM` and are re-exported from `llm/__init__.py`.
- Provider configuration comes from `os.getenv` at construction time; clients are stored as private attributes (`self.__client`, name-mangled).
- Async API throughout (`AsyncTogether`); all LLM calls are `async def`.
- Responses are normalized into `LLM.SimpleResponse` — callers see a uniform shape regardless of vendor.
- `parallelism()` advertises how many concurrent requests a provider can sustain; it is part of the interface contract.
- No type hints on most signatures, minimal comments/docstrings, no logging — match that lightweight style unless a deviation is justified. The README explicitly says existing providers are "a reference, not a template" — deviating from their patterns is acceptable if the new provider (Gemini/Vertex) doesn't fit, as long as the reason is documented.

## Testing and validation strategy

- The exercise's core deliverable is empirical — the write-up lives in `WRITEUP.md`; the harness and probe live in `loadtest/`, kept separate from the provider library code, and raw run data in `results/`.
- `tests/` currently contains only a live smoke test (requires ADC + `GOOGLE_CLOUD_PROJECT`); there is no mocked/unit suite.
- Key harness properties to preserve: open-loop arrivals (closed-loop hides overload), paced jittered requests (bursts trigger throttling), stop conditions on both error rate and latency, and the event-loop lag monitor (above ~75 rps a single client process saturates and latency numbers become client-contaminated).

## Security considerations

- Never commit credentials: `.env` and `.secrets` are gitignored; keep API keys in environment variables only.
- Two credential regimes exist: `TOGETHER_API_KEY` (env var) for the existing provider, and Google Cloud / `gcloud` application-default credentials for Vertex. Do not write keys or tokens into source files.
