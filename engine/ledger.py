"""Durable results: one append-only JSONL file per worker.

Not a shared file, and not a central in-memory buffer. The reasoning, from
DESIGN.md 5.5:

* **Blast radius.** A central buffer converts N independent small losses into
  one correlated large one -- a coordinator failure loses every worker's
  buffered window at once.
* **No IPC in the data path.** Routing results through a coordinator means
  pickling across a process boundary, making it a serialisation bottleneck in
  a system already CPU-constrained at high concurrency.
* **Zero write contention.** Separate files share no lock. This is the one
  thing an embedded database is genuinely worse at -- both SQLite and DuckDB
  serialise writers.
* **It costs nothing.** At LLM latencies (measured: ~7s per request) the
  result path is a handful of writes per second per worker. Write throughput
  will never be the binding constraint.

Writes go through a bounded queue drained by a single consumer coroutine, so
the request path never touches the disk. Serialisation and the write itself
happen in a worker thread, in batches, so a slow disk cannot stall the event
loop and every in-flight request with it.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from llm.dispositions import Disposition
from llm.result import GenerationResult

from .work import WorkItem

SCHEMA_VERSION = 1

#: Dispositions worth reissuing on resume, because the outcome could differ.
#: Everything else is deterministic given the same request: reissuing a
#: prompt block or a malformed request buys an identical answer and a second
#: bill. ``CLIPPED`` is retryable because it is usually a configuration fault
#: -- once the output cap is sized correctly the same item can succeed.
RETRYABLE_DISPOSITIONS = frozenset(
    {
        Disposition.THROTTLED,
        Disposition.UPSTREAM_FAULT,
        Disposition.DEADLINE_EXCEEDED,
        Disposition.LINK_FAULT,
        Disposition.VOID,
        Disposition.CLIPPED,
    }
)


class LedgerClosed(RuntimeError):
    """Write attempted against a ledger that is not open."""


@dataclass(slots=True)
class LedgerStats:
    """Counters for progress display and the run report."""

    queued: int = 0
    written: int = 0
    bytes_written: int = 0
    batches: int = 0
    dispositions: Counter = field(default_factory=Counter)

    @property
    def pending(self) -> int:
        return self.queued - self.written


def build_record(
    item: WorkItem,
    result: GenerationResult,
    *,
    batch_id: str,
    lane_id: int,
    enqueued_at: str | None = None,
    dispatch_delay_ms: float = 0.0,
    gate_delay_ms: float = 0.0,
) -> dict[str, Any]:
    """Compose the JSONL record described in DESIGN.md 7.

    Written for failed requests too, with whatever partial data survived. A run
    that records only successes cannot answer any question about why the
    failures failed, which is the only question a load test is really asking.
    """
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "batch_id": batch_id,
        "lane_id": lane_id,
        **item.context(),
        "enqueued_at": enqueued_at,
        "dispatch_delay_ms": round(dispatch_delay_ms, 3),
        "gate_delay_ms": round(gate_delay_ms, 3),
    }
    record.update(result.as_record())
    return record


class Ledger:
    """Append-only JSONL sink for one worker.

    Use as an async context manager, or call :meth:`open` and :meth:`close`.
    """

    #: Sentinel pushed to wake the consumer for shutdown.
    _STOP = object()

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        queue_size: int = 4096,
        batch_max: int = 64,
        fsync_on_close: bool = True,
    ) -> None:
        self.path = Path(path)
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_size)
        self._batch_max = batch_max
        self._fsync_on_close = fsync_on_close
        self._handle: Any = None
        self._consumer: asyncio.Task[None] | None = None
        self.stats = LedgerStats()

    async def __aenter__(self) -> "Ledger":
        await self.open()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def open(self) -> None:
        if self._consumer is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Append, never truncate: a resumed run must not destroy the records
        # that told it what to skip.
        self._handle = await asyncio.to_thread(
            open, self.path, "a", encoding="utf-8", newline="\n"
        )
        self._consumer = asyncio.create_task(self._consume(), name=f"ledger:{self.path.name}")

    async def write(self, record: Mapping[str, Any]) -> None:
        """Hand a record to the writer.

        Awaits only if the queue is full, which is deliberate. The alternative
        to backpressure is dropping records, and a dataset that silently loses
        rows under load is worse than a run that slows down -- especially here,
        where continuing means paying for requests whose results we cannot
        store. At measured latencies the queue holds minutes of output, so this
        should never actually block.
        """
        if self._consumer is None:
            raise LedgerClosed(f"ledger {self.path} is not open")
        self.stats.queued += 1
        await self._queue.put(dict(record))

    async def drain(self) -> None:
        """Block until everything queued so far has reached the file."""
        await self._queue.join()

    async def close(self) -> None:
        """Flush, stop the consumer, and close the file."""
        if self._consumer is None:
            return
        await self._queue.put(self._STOP)
        await self._consumer
        self._consumer = None
        if self._handle is not None:
            await asyncio.to_thread(self._finalise)
            self._handle = None

    def _finalise(self) -> None:
        self._handle.flush()
        if self._fsync_on_close:
            os.fsync(self._handle.fileno())
        self._handle.close()

    async def _consume(self) -> None:
        while True:
            first = await self._queue.get()
            if first is self._STOP:
                self._queue.task_done()
                return

            batch = [first]
            # Opportunistically coalesce: one thread hop and one write per
            # batch rather than per record.
            while len(batch) < self._batch_max:
                try:
                    nxt = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is self._STOP:
                    await self._flush(batch)
                    for _ in batch:
                        self._queue.task_done()
                    self._queue.task_done()
                    return
                batch.append(nxt)

            await self._flush(batch)
            for _ in batch:
                self._queue.task_done()

    async def _flush(self, batch: Sequence[Mapping[str, Any]]) -> None:
        blob = "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in batch
        )
        await asyncio.to_thread(self._write_blob, blob)
        self.stats.written += len(batch)
        self.stats.bytes_written += len(blob.encode("utf-8"))
        self.stats.batches += 1
        for record in batch:
            disposition = record.get("disposition")
            if disposition:
                self.stats.dispositions[disposition] += 1

    def _write_blob(self, blob: str) -> None:
        self._handle.write(blob)
        # Flush per batch so a crash loses at most the final partial batch
        # rather than an arbitrary buffered window. Not fsync: that costs a
        # disk round trip per batch to defend against power loss, which is not
        # the failure this pipeline is exposed to.
        self._handle.flush()


# -- reading -------------------------------------------------------------


def ledger_paths(run_dir: str | os.PathLike[str]) -> list[Path]:
    """Every worker's file for a run, in lane order."""
    return sorted(Path(run_dir).glob("observations-*.jsonl"))


def read_records(
    path: str | os.PathLike[str],
    *,
    on_corrupt: list[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield records, skipping lines that will not parse.

    A process killed mid-write leaves a torn final line. That costs one record
    and must not cost the file: raising here would make an interrupted run
    unresumable, which is precisely when resume is wanted. Line numbers of
    skipped lines are appended to ``on_corrupt`` when supplied, so the loss is
    reported rather than silent.
    """
    target = Path(path)
    if not target.exists():
        return
    with open(target, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if on_corrupt is not None:
                    on_corrupt.append(lineno)


def read_run(run_dir: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Every record from every worker in a run."""
    for path in ledger_paths(run_dir):
        yield from read_records(path)


def completed_item_ids(
    run_dir: str | os.PathLike[str],
    *,
    retryable: Iterable[Disposition | str] = RETRYABLE_DISPOSITIONS,
) -> set[str]:
    """Item ids a resumed run should skip.

    An item counts as done when its recorded disposition could not change on a
    reissue. Transient faults are excluded so resume retries them; so is
    ``clipped``, which is usually a mis-sized output cap and can succeed once
    the configuration is fixed.

    Where an item appears more than once -- it was retried in an earlier run --
    the last record wins, since that is the outcome that stands.
    """
    retry_values = {
        d.value if isinstance(d, Disposition) else str(d) for d in retryable
    }
    latest: dict[str, str] = {}
    for record in read_run(run_dir):
        item_id = record.get("item_id")
        if item_id is None:
            continue
        latest[item_id] = record.get("disposition", "")
    return {
        item_id
        for item_id, disposition in latest.items()
        if disposition and disposition not in retry_values
    }


__all__ = [
    "RETRYABLE_DISPOSITIONS",
    "SCHEMA_VERSION",
    "Ledger",
    "LedgerClosed",
    "LedgerStats",
    "build_record",
    "completed_item_ids",
    "ledger_paths",
    "read_records",
    "read_run",
]
