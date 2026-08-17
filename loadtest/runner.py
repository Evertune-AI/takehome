import sys
import asyncio
import time
import random
from dataclasses import dataclass, field
from typing import Optional
from llm import LLM
from loadtest.prompts import PromptItem

_SLOW_SINGLE_ATTEMPT_THRESHOLD_S = 25.0

@dataclass
class RequestResult:
    prompt_kind: str
    started_at: float
    latency_s: float
    success: bool
    input_tokens: int = 0
    output_tokens: int = 0
    attempt_count: int = 1
    error_type: Optional[str] = None
    error_detail: Optional[str] = None

@dataclass
class LoadTestResult:
    results: list = field(default_factory=list)
    wall_clock_s: float = 0.0

async def _worker(llm: LLM, queue: asyncio.Queue, results: list, temperature: float):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        request_timer_start = time.monotonic()
        timestamp = time.time()
        try:
            response = await llm.ask_generic_question(item.system_prompt, item.question, temperature)
            latency = time.monotonic() - request_timer_start
            if latency > _SLOW_SINGLE_ATTEMPT_THRESHOLD_S and response.attempt_count == 1:
                print(
                    f"[warn] slow single-attempt request: latency={latency:.1f}s "
                    f"(attempt_count=1, kind={item.kind}) — provider took this long "
                    f"on ONE try, no retry/timeout was triggered on our end. "
                    f"This did not surface as an error.",
                    file=sys.stderr,
                )
            results.append(RequestResult(
                prompt_kind= item.kind, 
                started_at=timestamp,
                latency_s=latency,
                success=True,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                attempt_count=response.attempt_count
            ))
        except Exception as e:
            error_type = getattr(e, "code", None) or type(e).__name__
            latency = time.monotonic() - request_timer_start
            results.append(RequestResult(
                prompt_kind= item.kind, 
                started_at=timestamp,
                latency_s=latency,
                success=False,
                error_type=str(error_type),
                error_detail=str(e)[:200]
            ))
        finally:
            queue.task_done()

async def run_steady_state(
        llm: LLM, prompt_pool: list[PromptItem], concurrency: int, 
        total_requests: int, temperature: float=0.7
    ) -> LoadTestResult:
    queue = asyncio.Queue()
    for _ in range(total_requests):
        queue.put_nowait(random.choice(prompt_pool))
    for _ in range(concurrency):
        queue.put_nowait(None)
    results = []
    batch_timer_start = time.monotonic()
    workers = [asyncio.create_task(_worker(llm, queue, results, temperature)) for _ in range(concurrency)]
    await queue.join()
    for worker in workers:
        worker.cancel()
    elapsed = time.monotonic() - batch_timer_start
    return LoadTestResult(results, elapsed)

async def run_ramp(
        llm, prompt_pool, start_concurrency, max_concurrency, 
        step, requests_per_step, temperature=0.7
    ) -> dict:
    by_step = {}
    concurrency = start_concurrency
    while concurrency <= max_concurrency:
        step_result = await run_steady_state(
            llm, prompt_pool, concurrency, requests_per_step, temperature)
        by_step[concurrency] = step_result
        concurrency += step
    return by_step