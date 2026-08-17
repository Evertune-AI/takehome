# Load-test evidence

These reports are the curated evidence for the findings in [`FINDINGS.md`](../FINDINGS.md). Google Cloud project identifiers have been redacted. Stored answers were generated only from the five nonsensitive synthetic prompts defined in `load_test.py`.

## Selected reports

| Report | Why it is included |
|---|---|
| [`calibration-thinking-disabled.json`](calibration-thinking-disabled.json) | Ten-request sequential latency and token baseline. |
| [`calibration-dynamic-thinking-256-truncated.json`](calibration-dynamic-thinking-256-truncated.json) | Controlled same-cap comparison showing thinking tokens crowding out visible answers. |
| [`calibration-dynamic-thinking.json`](calibration-dynamic-thinking.json) | Dynamic-thinking calibration with a 512-token limit and strict truncation rejection. |
| [`concurrency-2-thinking-disabled.json`](concurrency-2-thinking-disabled.json) | Clean low-concurrency scaling result. |
| [`concurrency-5-thinking-disabled.json`](concurrency-5-thinking-disabled.json) | Best observed throughput and clean initial concurrency-5 result. |
| [`concurrency-10-thinking-disabled.json`](concurrency-10-thinking-disabled.json) | Shows throughput regression and severe p99 tail latency at the original default. |
| [`concurrency-5-thinking-disabled-replicate.json`](concurrency-5-thinking-disabled-replicate.json) | Repeated concurrency-5 run containing a 429 and long-tail responses. |
| [`concurrency-5-raw-pair.json`](concurrency-5-raw-pair.json) | Raw half of the reliability comparison; contains a structured 429 failure. |
| [`concurrency-5-retry-pair.json`](concurrency-5-retry-pair.json) | Retry-configured half; performed zero retries and therefore does not prove live retry recovery. |

## Schema history

The harness evolved during the experiment. Earlier reports do not contain every field added later:

- The calibration report predates complete warm-up token accounting.
- Reports created before structured API error support retain the error class and message but may not have `error_code` or `error_status` fields.
- The paired raw/retry reports contain the final retry and structured-error schema.
- The 512-token dynamic report predates failed-response token accounting, so its rejected request's usage is not included in that artifact's totals. The current harness does capture such usage.

Measured request, latency, token, answer, and error values have not been rewritten. Only the project identifier was replaced with `[redacted]` for sharing.
