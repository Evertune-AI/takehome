from tests.load_tests.stage import Stage
from tests.load_tests.result import Result
from llm.llm import LLM
from llm.fan_out.parallel_llm_caller import ParallelLLMCaller
import asyncio
import random
import time


class Runner:
    """Runs a given load test setup."""

    def __init__(
        self,
        llm_client: LLM,
        prompts: list[str],
        temperature: float = 1.0,
        request_timeout: float = 120,
    ):
        self._llm_client = llm_client
        self._prompts = prompts
        self._temperature = temperature
        self._request_timeout = request_timeout

    async def run_stage(
        self, concurrent_requests: int, per_stage_duration_s: int
    ) -> Stage:
        print(
            f"Running stage at concurrency {concurrent_requests} for {per_stage_duration_s} seconds"
        )
        llm_parallel_client = ParallelLLMCaller(
            self._llm_client, max_concurrency=concurrent_requests
        )
        loop = asyncio.get_running_loop()

        stage_start = loop.time()
        stage_end = stage_start + per_stage_duration_s

        results: list[Result] = []

        async def worker() -> None:
            while loop.time() < stage_end:
                result = await self._call_once(llm_parallel_client)
                results.append(result)

        await asyncio.gather(*(worker() for _ in range(concurrent_requests)))

        return Stage(
            concurrency=concurrent_requests,
            stage_duration=loop.time()-stage_start,
            results=results,
        )

    async def _call_once(self, llm_client: LLM) -> Result:
        question = random.choice(self._prompts)

        request = LLM.SimpleRequest(
            system_prompt="", question=question, temperature=self._temperature
        )
        start_time = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                llm_client.ask_generic_question(request), self._request_timeout
            )
            return Result(
                timestamp=time.time(),
                response_time_s=(time.perf_counter() - start_time),
                success=True,
                question=question,
                answer=response.answer,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                thinking_tokens=response.thinking_tokens,
                tool_tokens=response.tool_tokens
            )
        except Exception as e:
            return Result(
                timestamp=time.time(),
                response_time_s=(time.perf_counter() - start_time),
                success=False,
                question=question,
                error_type=type(e).__name__,
                error_str=repr(e),
            )
