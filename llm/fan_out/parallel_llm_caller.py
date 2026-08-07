import asyncio

from llm.llm import LLM


class ParallelLLMCaller(LLM):
    """Adds parallelism support to any `LLM`."""

    def __init__(self, llm: LLM, max_concurrency: int):
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        self._llm = llm
        self._max_concurrency = max_concurrency
        self._gate = asyncio.Semaphore(max_concurrency)

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    async def ask_generic_question(
        self, simple_request: LLM.SimpleRequest
    ) -> LLM.SimpleResponse:
        async with self._gate:
            return await self._llm.ask_generic_question(simple_request=simple_request)
