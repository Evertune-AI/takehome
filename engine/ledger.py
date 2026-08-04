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

#: 2 split answer text out of the observation record into its own stream.
SCHEMA_VERSION = 2

OBSERVATIONS_PREFIX = "observations"
RESPONSES_PREFIX = "responses"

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


def build_observation(
    item: WorkItem,
    result: GenerationResult,
    *,
    batch_id: str,
    lane_id: int,
    enqueued_at: str | None = None,
    dispatch_delay_ms: float = 0.0,
    gate_delay_ms: float = 0.0,
) -> dict[str, Any]:
    """How the request behaved: outcome, timings, cost. No answer text.

    Written for failed requests too, with whatever partial data survived. A run
    that records only successes cannot answer any question about why the
    failures failed, which is the only question a load test is really asking.

    Domain context (``template_id``, ``category``, ``brands_asked``) stays here
    rather than moving to the response stream, because it is what performance
    gets grouped *by* -- "which template is slowest" is a question about this
    file. Response analysis joins back on ``(batch_id, item_id)``.

    ``answer_chars`` is kept even though the text is not: answer length is a
    performance and quality signal in its own right -- it is how clipping shows
    up in aggregate -- and one integer is cheaper than reading the other file.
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
    outcome = result.as_record()
    answer = outcome.pop("answer", None)
    record.update(outcome)
    record["answer_chars"] = len(answer) if answer else 0
    return record


def build_response(
    item: WorkItem,
    result: GenerationResult,
    *,
    batch_id: str,
    lane_id: int,
) -> dict[str, Any]:
    """What the model said. Join keys plus the text.

    Deliberately minimal, because this is the larger of the two streams by a
    wide margin -- measured at 51% of total bytes on 165-token answers, and
    rising with output length. Everything normalises toward the smaller file.

    ``disposition`` is the one duplicated field. It is carried so that mention
    counting can filter to usable answers without a join, which is the single
    most common thing this file is read for. A truncated ranking must never be
    counted as though it were complete.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "batch_id": batch_id,
        "lane_id": lane_id,
        "item_id": item.item_id,
        "disposition": result.disposition.value,
        "answer": result.answer,
    }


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


class RunLedger:
    """The two streams a run produces, opened and closed together.

    Split because they are read for different reasons and have very different
    sizes. Answer text was measured at 51% of total bytes on 165-token answers,
    and the share rises with output length -- so a load test that does not care
    what the model said was paying roughly double the write bandwidth for
    content it would never look at.

    Each stream can be disabled independently. Turning off ``responses`` keeps
    every performance number while removing the bulk of the IO; turning off
    both removes the ledger from the measurement entirely, which is worth doing
    once to confirm it was never the bottleneck.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        *,
        lane_id: int = 0,
        observations: bool = True,
        responses: bool = True,
        queue_size: int = 4096,
        batch_max: int = 64,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.lane_id = lane_id
        self.observations = (
            Ledger(
                self.run_dir / f"{OBSERVATIONS_PREFIX}-{lane_id}.jsonl",
                queue_size=queue_size,
                batch_max=batch_max,
            )
            if observations
            else None
        )
        self.responses = (
            Ledger(
                self.run_dir / f"{RESPONSES_PREFIX}-{lane_id}.jsonl",
                queue_size=queue_size,
                batch_max=batch_max,
            )
            if responses
            else None
        )

    @property
    def streams(self) -> list[Ledger]:
        return [s for s in (self.observations, self.responses) if s is not None]

    @property
    def persisting(self) -> bool:
        return bool(self.streams)

    async def __aenter__(self) -> "RunLedger":
        await self.open()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def open(self) -> None:
        for stream in self.streams:
            await stream.open()

    async def close(self) -> None:
        for stream in self.streams:
            await stream.close()

    async def drain(self) -> None:
        for stream in self.streams:
            await stream.drain()

    async def record(
        self,
        item: WorkItem,
        result: GenerationResult,
        *,
        batch_id: str,
        enqueued_at: str | None = None,
        dispatch_delay_ms: float = 0.0,
        gate_delay_ms: float = 0.0,
    ) -> None:
        """Write one request to whichever streams are enabled."""
        if self.observations is not None:
            await self.observations.write(
                build_observation(
                    item,
                    result,
                    batch_id=batch_id,
                    lane_id=self.lane_id,
                    enqueued_at=enqueued_at,
                    dispatch_delay_ms=dispatch_delay_ms,
                    gate_delay_ms=gate_delay_ms,
                )
            )
        if self.responses is not None:
            await self.responses.write(
                build_response(item, result, batch_id=batch_id, lane_id=self.lane_id)
            )

    @property
    def stats(self) -> dict[str, LedgerStats | None]:
        return {
            "observations": self.observations.stats if self.observations else None,
            "responses": self.responses.stats if self.responses else None,
        }


# -- reading -------------------------------------------------------------


def ledger_paths(
    run_dir: str | os.PathLike[str], *, prefix: str = OBSERVATIONS_PREFIX
) -> list[Path]:
    """Every worker's file for a run, in lane order."""
    return sorted(Path(run_dir).glob(f"{prefix}-*.jsonl"))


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
    """Every observation from every worker in a run."""
    for path in ledger_paths(run_dir, prefix=OBSERVATIONS_PREFIX):
        yield from read_records(path)


def read_responses(run_dir: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Every answer from every worker in a run."""
    for path in ledger_paths(run_dir, prefix=RESPONSES_PREFIX):
        yield from read_records(path)


def join_run(run_dir: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Observations with their answer text reattached, for analysis needing both.

    Joins on ``(batch_id, item_id)``. Answers are held in memory, so this is
    for reading a run rather than for anything on a hot path; the streams are
    separate precisely so most callers never need this.
    """
    answers = {
        (r.get("batch_id"), r.get("item_id")): r.get("answer")
        for r in read_responses(run_dir)
    }
    for observation in read_run(run_dir):
        key = (observation.get("batch_id"), observation.get("item_id"))
        yield {**observation, "answer": answers.get(key)}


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
    "OBSERVATIONS_PREFIX",
    "RESPONSES_PREFIX",
    "RETRYABLE_DISPOSITIONS",
    "SCHEMA_VERSION",
    "Ledger",
    "LedgerClosed",
    "LedgerStats",
    "RunLedger",
    "build_observation",
    "build_response",
    "completed_item_ids",
    "join_run",
    "ledger_paths",
    "read_records",
    "read_responses",
    "read_run",
]
