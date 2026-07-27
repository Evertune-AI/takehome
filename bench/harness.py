"""Load drivers.

Two modes, because they answer different questions and conflating them is how a
saturated service gets reported as linearly scalable.

**Closed loop** — N workers, each issuing the next request the moment its
previous one returns. Offered load is therefore *defined by* the service's
response time: if the backend slows down, the client automatically sends less.
Throughput cannot collapse, so a throughput-vs-concurrency curve always looks
like it is scaling, and the backpressure hides entirely in the latency tail.
This is the right tool for finding where the knee is, and the wrong tool for
saying what latency a user would see.

**Open loop** — requests are issued on a Poisson arrival schedule, whatever the
service is doing. Offered load is fixed by the experiment, not negotiated with
the backend, so a slowing service shows up as work piling up rather than as work
never offered. That is what closed-loop testing structurally cannot show you.

⚠️ Read `queue_delay_s` and `admission_wait_s` together. `queue_delay_s` is
stamped at the top of `_execute_one`, *before* the request blocks on the
limiter, so it sees only asyncio dispatch lag — measured at 2.4ms while requests
were actually waiting 16.5s. It is not a backpressure detector on its own.
`admission_wait_s`, recorded inside the limiter slot, is the one that sees it.

Reporting only closed-loop numbers is the most common way a load test flatters
the system under test, and it is the likeliest explanation for two careful
people measuring the same Vertex endpoint and reporting "linear to 300
concurrent" and "saturates at 16" respectively.
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from bench.pricing import cost_of
from bench.probe import ClientProbe
from bench.record import RequestRecord, RunWriter, outcome_for
from bench.workloads import Workload
from llm.errors import LLMError
from llm.llm import LLM
from llm.retry import outcome_of
from llm.types import CompletionRequest


@dataclass
class RunConfig:
    """One experiment arm: which workload, and the knobs applied to every request."""

    workload: Workload
    temperature: float = 0.0
    reasoning_tokens: int | None = None
    stream: bool = False
    seed: int = 0
    label: str = ""

    def request_for(self, prompt: str) -> CompletionRequest:
        """Build the request for one prompt under this configuration."""
        return CompletionRequest(
            question=prompt,
            system_prompt=self.workload.system_prompt,
            temperature=self.temperature,
            max_output_tokens=self.workload.max_output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            stream=self.stream,
        )


async def _execute_one(
    provider: LLM,
    config: RunConfig,
    *,
    run_id: str,
    seq: int,
    prompt: str,
    scheduled_at: float | None,
) -> RequestRecord:
    """Issue one request and turn whatever happens into a record.

    Never raises: a load driver that dies on the first error cannot measure
    error rates.
    """
    started_at = time.time()
    started_perf = time.perf_counter()

    record = RequestRecord(
        run_id=run_id,
        seq=seq,
        workload=config.workload.name,
        started_at=started_at,
        latency_s=0.0,
        scheduled_at=scheduled_at,
        queue_delay_s=(started_at - scheduled_at) if scheduled_at is not None else None,
        concurrency_limit=provider.limiter.limit,
        in_flight=provider.limiter.in_flight,
    )

    def record_failure(exc: BaseException) -> None:
        """Fill in a failed request from whatever the exception carries.

        Shared by both except branches on purpose. They diverged once — the
        `LLMError` branch read the retry history while the generic branch set
        only the error class — and the generic branch is not the rare path it
        looks like: `_classify` does not recognize `httpx.ReadError` or
        `WriteError`, which is what a connection reset under load actually
        raises. A request that saw two 429s and then a reset was recorded as one
        attempt with no status codes, deleting those 429s from the
        offered-attempt error rate. `outcome_of` accepts any exception, so there
        is no reason for the two paths to differ.
        """
        outcome = outcome_of(exc)
        record.latency_s = time.perf_counter() - started_perf
        record.outcome = "error"
        record.error_class = type(exc).__name__
        record.status_code = getattr(exc, "status_code", None)
        record.attempts = max(outcome.attempts, 1)
        record.retry_count = outcome.retry_count
        record.retry_status_codes = outcome.status_codes
        record.backoff_s = outcome.backoff_s
        # Providers attach this to the exception for the same reason the retry
        # history is attached: the failed population is where the longest waits
        # are, and excluding it understates client-side queueing.
        record.admission_wait_s = getattr(exc, "admission_wait_s", 0.0)

    try:
        completion = await provider.complete(config.request_for(prompt))
    except LLMError as exc:
        record_failure(exc)
    except Exception as exc:
        record_failure(exc)
    else:
        record.latency_s = completion.latency_s
        record.ttft_s = completion.ttft_s
        record.attempts = completion.attempts
        record.outcome = outcome_for(completion)
        record.input_tokens = completion.usage.input_tokens
        record.output_tokens = completion.usage.output_tokens
        record.reasoning_tokens = completion.usage.reasoning_tokens
        record.cached_input_tokens = completion.usage.cached_input_tokens
        record.finish_reason = completion.finish_reason.value
        record.raw_finish_reason = completion.raw_finish_reason
        record.serving_tier = completion.serving_tier.value
        record.model = completion.model
        record.cost_usd = cost_of(completion.model, completion.usage)
        record.retry_count = len(completion.retry_status_codes)
        record.retry_status_codes = list(completion.retry_status_codes)
        record.backoff_s = completion.backoff_s
        record.admission_wait_s = completion.admission_wait_s

    return record


def _collect_failure(
    tasks: set[asyncio.Task[None]], failures: list[BaseException]
) -> Callable[[asyncio.Task[None]], None]:
    """Done-callback that records a task's exception before discarding it."""

    def callback(task: asyncio.Task[None]) -> None:
        tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                failures.append(exc)

    return callback


@dataclass
class RunResult:
    """Everything one run produced: its records, timing, and health warnings."""

    run_id: str
    mode: str
    records: list[RequestRecord]
    started_at: float
    ended_at: float
    meta: dict[str, Any]
    health_warnings: list[str]

    @property
    def wall_clock_s(self) -> float:
        """Wall-clock seconds from first request issued to last one finished."""
        return self.ended_at - self.started_at


async def run_closed_loop(
    provider: LLM,
    config: RunConfig,
    *,
    concurrency: int,
    n_requests: int | None = None,
    duration_s: float | None = None,
    writer: RunWriter | None = None,
    run_id: str | None = None,
    on_record: Callable[[RequestRecord], None] | None = None,
) -> RunResult:
    """N workers looping until a request budget or a deadline is reached."""
    if n_requests is None and duration_s is None:
        raise ValueError("closed loop needs n_requests or duration_s")

    run_id = run_id or uuid.uuid4().hex[:12]
    prompts = config.workload.cycle(seed=config.seed)
    records: list[RequestRecord] = []
    counter = 0
    lock = asyncio.Lock()
    started = time.time()
    deadline = (time.perf_counter() + duration_s) if duration_s else None

    async def next_job() -> tuple[int, str] | None:
        nonlocal counter
        async with lock:
            if n_requests is not None and counter >= n_requests:
                return None
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            counter += 1
            return counter - 1, next(prompts)

    async def worker() -> None:
        while (job := await next_job()) is not None:
            seq, prompt = job
            record = await _execute_one(
                provider, config, run_id=run_id, seq=seq, prompt=prompt, scheduled_at=None
            )
            records.append(record)
            if writer is not None:
                writer.record(record)
            if on_record is not None:
                on_record(record)

    async with ClientProbe(
        limiter=provider.limiter,
        on_sample=(writer.sample if writer is not None else None),
    ) as probe:
        await asyncio.gather(*(worker() for _ in range(concurrency)))

    return RunResult(
        run_id=run_id,
        mode="closed_loop",
        records=records,
        started_at=started,
        ended_at=time.time(),
        meta={
            "concurrency": concurrency,
            "n_requests": n_requests,
            "duration_s": duration_s,
            "limiter": provider.limiter.describe(),
        },
        health_warnings=probe.health_warnings(),
    )


async def run_open_loop(
    provider: LLM,
    config: RunConfig,
    *,
    rate_rps: float,
    duration_s: float,
    max_in_flight: int = 2000,
    writer: RunWriter | None = None,
    run_id: str | None = None,
    on_record: Callable[[RequestRecord], None] | None = None,
) -> RunResult:
    """Poisson arrivals at `rate_rps`, independent of how the service is doing.

    `max_in_flight` is a safety valve, not a concurrency limit: if the service
    stalls completely, an unbounded open loop will exhaust memory and file
    descriptors long before the experiment ends. Arrivals dropped at that cap
    are counted and surfaced, because a silently truncated offered load would
    turn this back into a closed-loop test wearing a disguise.
    """
    run_id = run_id or uuid.uuid4().hex[:12]
    prompts = config.workload.cycle(seed=config.seed)
    rng = random.Random(config.seed)
    records: list[RequestRecord] = []
    tasks: set[asyncio.Task[None]] = set()
    dropped = 0
    requested = 0
    started = time.time()
    started_perf = time.perf_counter()

    task_failures: list[BaseException] = []

    async def issue(seq: int, prompt: str, scheduled_at: float) -> None:
        record = await _execute_one(
            provider, config, run_id=run_id, seq=seq, prompt=prompt, scheduled_at=scheduled_at
        )
        records.append(record)
        if writer is not None:
            writer.record(record)
        if on_record is not None:
            on_record(record)

    async with ClientProbe(
        limiter=provider.limiter,
        on_sample=(writer.sample if writer is not None else None),
    ) as probe:
        seq = 0
        # Absolute schedule, computed forward from the start. Deriving each
        # arrival from "now" instead would let scheduling delay accumulate and
        # silently lower the actual offered rate — the same drift this mode
        # exists to expose.
        next_arrival = started_perf
        while True:
            next_arrival += rng.expovariate(rate_rps)
            if next_arrival - started_perf > duration_s:
                break

            sleep_for = next_arrival - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

            requested += 1
            if len(tasks) >= max_in_flight:
                dropped += 1
                continue

            scheduled_wall = started + (next_arrival - started_perf)
            task = asyncio.create_task(issue(seq, next(prompts), scheduled_wall))
            tasks.add(task)
            # Retrieve the exception here as well as discarding the task. The
            # discard removes it from the set before the final gather can see
            # it, so a failure in `writer.record` (a full disk, say) would
            # otherwise leave the run reporting success with incomplete data.
            task.add_done_callback(_collect_failure(tasks, task_failures))
            seq += 1

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    warnings = probe.health_warnings()
    if task_failures:
        warnings.append(
            f"{len(task_failures)} request task(s) failed outside the request itself "
            f"(first: {type(task_failures[0]).__name__}: {task_failures[0]}) — "
            f"the persisted records for this run are incomplete"
        )
    if dropped:
        warnings.append(
            f"{dropped} arrivals dropped at the max_in_flight={max_in_flight} safety "
            f"valve — offered load was below the requested {rate_rps} rps"
        )

    return RunResult(
        run_id=run_id,
        mode="open_loop",
        records=records,
        started_at=started,
        ended_at=time.time(),
        meta={
            "rate_rps": rate_rps,
            "duration_s": duration_s,
            "requested_arrivals": requested,
            "dropped_arrivals": dropped,
            "limiter": provider.limiter.describe(),
        },
        health_warnings=warnings,
    )
