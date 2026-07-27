# Working in this repo

Conventions and invariants for anyone — human or agent — changing this code.
Only the non-obvious things are here; the rest is in [README.md](README.md) and
[FINDINGS.md](FINDINGS.md).

## Commands

```bash
python -m pytest -q                                  # 112 offline tests, no network
RUN_LIVE_TESTS=1 python -m pytest -m live -q         # hits Vertex, costs money
ruff check . && ruff format --check .
python -m bench.run --experiment sweep               # dry run: prints cost, spends nothing
python -m bench.run --experiment sweep --confirm     # actually spends
python -m bench.analyze bench/results --charts bench/results
python -m bench.archive pack bench/results           # fold loose runs into runs.zip
```

## Invariants — breaking these silently corrupts the results

**`Usage.output_tokens` must include reasoning tokens.** Vertex reports thinking
separately from visible output and bills both at the output rate. Reading only
`candidates_token_count` under-reports the bill by whatever the model chose to
think, which is unbounded and per-request variable. `tests/test_contracts.py`
pins the SDK field names so a rename fails loudly instead of degrading to zero.

**Never enable the SDK's retries.** `retry_options=None` means no retries; a
bare `HttpRetryOptions()` silently enables 5 attempts across 408/429/5xx. That
absorbs throttling below the instrumentation and makes a load test report a
near-zero error rate while the backend sheds load. Retries belong in
`llm/retry.py`, where attempts are counted and returned.

**`Completion.answer` is `str | None` on purpose.** Vertex returns HTTP 200 with
no usable text on safety blocks and on `MAX_TOKENS`-during-thinking. Do not add
`or ""` at a call site; branch on `finish_reason`, or use `.text` if you want it
to raise.

**Every exit path must carry its accounting.** `with_retries` attaches a
`RetryOutcome` to any escaping exception, and the harness reads it in *both*
except branches. Four separate bugs came from one path forgetting: each time, a
failed request reported "one attempt, no failures" and its 429s vanished from
the offered-attempt error rate. If you add a raise or an except, check what it
loses.

**Report both error rates, never one.** Offered-attempt (failed attempts / all
attempts — what the service did) and delivered-failure (requests with no usable
answer — what the caller saw) can differ by an order of magnitude on the same
run. `bench/analyze.py` emits both; keep it that way.

**`max_output_tokens` is a combined budget for thinking *and* visible output.**
Any experiment sweeping `thinking_budget` must use a cap well above the largest
budget, or it measures the two parameters colliding rather than the thing under
test. `bench/workloads.py::ROOMY` exists for this.

**Retry history is returned, not ambient.** `with_retries` returns a
`RetryOutcome`; failures carry it on the exception (`outcome_of`). An earlier
`ContextVar` approach did not isolate across `asyncio.gather` — a task's context
copies the binding, not the list behind it.

**Latency includes client-side waiting.** `Completion.latency_s` is timed from
before limiter admission, so it contains `admission_wait_s` and `backoff_s`.
That is the honest end-to-end number, but subtract them before attributing
anything to the service.

## Load-test conventions

- **Every run that spends money is gated behind `--confirm`.** Dry run is the
  default. Do not invert this.
- **Duration-bounded runs cannot be cost-estimated from a guess.** One soak
  estimated 1,200 requests and issued 10,301. Derive `est_requests` from
  measured throughput, or use `n_requests`.
- **Reuse one client.** A fresh connection pool per run puts connection
  establishment into the latency tail; a warm shared pool was worth 37%
  throughput here. Use `warm_client=True`.
- **Sample sizes gate which statistic you may quote.** Nearest-rank p99 at n=100
  is the second-largest sample. Report p95 below a few hundred samples.
- **Run data is committed as `bench/results/runs.zip`**, not as loose files —
  gitignored so the repo cannot re-bloat. Pack before committing.

## Style

- Comments explain *why*, especially where the code looks wrong but isn't
  (`# noqa` lines all carry a reason).
- Docstrings should not claim properties the code does not have. Two bugs here
  survived because a docstring asserted an invariant that was never tested.
- New behavior needs a test that fails without it. Several tests in this repo
  were rewritten after a mutation showed they passed against broken code.
