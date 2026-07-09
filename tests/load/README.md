# Load tests

Load tests are run separately from pytest. They exercise concurrency, latency, and failure modes against live Gemini APIs.

## Prerequisites

- Google ADC configured (`gcloud auth application-default login`)
- Environment variables set (see `config.py`)

## Running

Run all phases in order (sequential baseline → concurrent sweep → rate-limit search → size sweeps):

```bash
python tests/load/google_load.py
```

Run a single phase:

```bash
python tests/load/google_load.py --phase single
python tests/load/google_load.py --phase sequential
python tests/load/google_load.py --phase concurrent --baseline-p95 0.92
python tests/load/google_load.py --phase rate-limit --initial-guess 50 --baseline-p95 0.92
python tests/load/google_load.py --phase prompt-size --concurrency 42
python tests/load/google_load.py --phase response-size --concurrency 42
```

## Options

| Flag | Description |
|------|-------------|
| `--phase` | `all` (default), `single`, `sequential`, `concurrent`, `rate-limit`, `prompt-size`, `response-size` |
| `--initial-guess` | Starting concurrency for rate-limit binary search (default: 50) |
| `--baseline-p95` | Baseline P95 latency in seconds from a prior sequential run |
| `--concurrency` | Discovered limit for prompt/response size sweeps |
| `--results-dir` | Output directory (default: `tests/load/results/`) |

## Output

Each phase writes a timestamped JSON file and prints a short stdout summary. Results are saved under `tests/load/results/` (gitignored).
