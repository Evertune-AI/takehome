"""Per-request records and JSONL persistence.

Two fields here exist specifically to prevent the two ways load-test numbers
lie:

``attempts``
    A request that succeeded on its third try is a success *and* two throttles.
    Reporting only the terminal outcome yields "0% errors" on a backend that is
    shedding load hard. Reporting only raw attempts yields "40% errors" on a
    backend that is serving every request fine after one backoff. Both numbers
    are needed, so both are recorded.

``queue_delay_s`` and ``admission_wait_s``
    Open-loop only: how late a request started relative to its arrival
    schedule, and how long it then waited for a concurrency slot. Both are
    needed. ``queue_delay_s`` is stamped before the limiter is touched, so it
    reflects only asyncio dispatch lag; ``admission_wait_s`` is what grows when
    the service slows and requests back up. Reading the first alone reports a
    saturated run as perfectly paced.
"""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llm.types import Completion


@dataclass
class RequestRecord:
    """Everything recorded about one request, one JSONL line per instance."""

    run_id: str
    seq: int
    workload: str

    started_at: float
    latency_s: float
    scheduled_at: float | None = None
    queue_delay_s: float | None = None
    ttft_s: float | None = None

    attempts: int = 1
    outcome: str = "ok"
    """ok | truncated | blocked | empty | error"""
    error_class: str | None = None
    status_code: int | None = None

    retry_count: int = 0
    """Failed attempts that were retried. Non-zero on requests that ultimately
    succeeded — the population that a terminal-outcome-only report erases."""
    retry_status_codes: list[int | None] = field(default_factory=list)
    """Status code per failed attempt, so 429 (throttling) can be separated from
    5xx (backend faults) rather than lumped into one 'errors' bucket."""
    admission_wait_s: float = 0.0
    """Time blocked on our own concurrency limiter before the request was issued.

    Distinguishes "the service is slow" from "our limiter is too tight" — they
    are identical in a latency histogram otherwise."""
    backoff_s: float = 0.0
    """Total time spent asleep between attempts. The part of end-to-end latency
    that is the client's own waiting, not the service's response time."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0

    finish_reason: str | None = None
    raw_finish_reason: str | None = None
    serving_tier: str | None = None
    model: str | None = None

    concurrency_limit: int | None = None
    in_flight: int | None = None
    cost_usd: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """True when this request produced a usable answer."""
        return self.outcome == "ok"


def outcome_for(completion: Completion) -> str:
    """Classify a completion into one of the harness's outcome buckets."""
    from llm.types import FinishReason

    if completion.finish_reason is FinishReason.BLOCKED:
        return "blocked"
    if completion.finish_reason is FinishReason.MAX_TOKENS:
        # Truncation with no text at all is a distinct failure from truncation
        # mid-sentence: the former means thinking ate the entire budget.
        return "truncated" if completion.answer else "empty"
    if not completion.answer:
        return "empty"
    # Defer to Completion.ok for the success case so the provider layer and the
    # harness cannot disagree about what "delivered" means. Without this, an
    # unmapped finish reason with text counted as goodput here while the
    # provider reported ok=False.
    return "ok" if completion.ok else "other"


class RunWriter:
    """Streams records to JSONL as they complete.

    Written incrementally rather than buffered so a run killed halfway — which
    happens, deliberately, when a soak goes wrong — still leaves usable data.
    """

    def __init__(self, path: str | os.PathLike[str], meta: dict[str, Any]) -> None:
        """Open `path` for writing and emit the run's metadata line."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        self._write({"_type": "meta", **meta})

    def _write(self, payload: dict[str, Any]) -> None:
        """Append one JSON line and flush it."""
        self._fh.write(json.dumps(payload, default=str) + "\n")
        self._fh.flush()

    def record(self, record: RequestRecord) -> None:
        """Append one request record."""
        self._write({"_type": "request", **asdict(record)})

    def sample(self, payload: dict[str, Any]) -> None:
        """A client-health sample from the probe."""
        self._write({"_type": "sample", **payload})

    def finalize(self, payload: dict[str, Any]) -> None:
        """Append metadata only known once the run has finished.

        Health warnings and dropped-arrival counts are produced after the last
        request lands. Without a second metadata line they exist only in the
        in-memory result, so re-analyzing the archived file later would treat a
        run whose offered load was silently truncated as perfectly valid.
        """
        self._write({"_type": "meta", **payload})

    def close(self) -> None:
        """Close the underlying file if it is still open."""
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> RunWriter:
        """Enter the context, returning this writer."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the file on the way out."""
        self.close()


def _read_text(source: Any) -> str:
    """Read a run, transparently handling gzip and archive members.

    Accepts a path or anything with ``read_text()`` — see ``bench.archive`` for
    why runs may live inside a zip rather than as loose files.
    """
    if hasattr(source, "read_text") and not isinstance(source, Path):
        return source.read_text()

    path = Path(source)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8")


def read_run(source: Any) -> tuple[dict[str, Any], list[RequestRecord], list[dict[str, Any]]]:
    """Load a run back into ``(meta, records, samples)``.

    ``source`` may be a path, a gzipped path, or a ``bench.archive.RunRef``.
    """
    meta: dict[str, Any] = {}
    records: list[RequestRecord] = []
    samples: list[dict[str, Any]] = []

    known = {f for f in RequestRecord.__dataclass_fields__}
    for line in _read_text(source).splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        kind = payload.pop("_type", "request")
        if kind == "meta":
            # Merge rather than replace: runs write a metadata line up front and
            # another once post-run warnings are known.
            meta.update(payload)
        elif kind == "sample":
            samples.append(payload)
        else:
            records.append(RequestRecord(**{k: v for k, v in payload.items() if k in known}))
    return meta, records, samples


def iter_runs(
    paths: Iterable[str | os.PathLike[str]],
) -> Iterator[tuple[dict[str, Any], list[RequestRecord], list[dict[str, Any]]]]:
    """Read several run files in sequence."""
    for path in paths:
        yield read_run(path)
