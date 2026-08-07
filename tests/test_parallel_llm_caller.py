import asyncio

from llm.fan_out.parallel_llm_caller import ParallelLLMCaller
from llm.llm import LLM

_REQUEST = LLM.SimpleRequest(system_prompt="", question="q", temperature=1.0)


class _CountingLLM(LLM):
    """Records the most calls that were ever in flight at the same moment."""

    def __init__(self):
        self.in_flight = 0
        self.peak_in_flight = 0

    async def ask_generic_question(
        self, simple_request: LLM.SimpleRequest
    ) -> LLM.SimpleResponse:
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.01)
            return LLM.SimpleResponse(answer="ok", input_tokens=1, output_tokens=1)
        finally:
            self.in_flight -= 1


async def test_never_exceeds_max_concurrency():
    """Tests that the ceiling is honored in ParallelLLMCaller"""
    llm = _CountingLLM()
    caller = ParallelLLMCaller(llm, max_concurrency=3)

    await asyncio.gather(*(caller.ask_generic_question(_REQUEST) for _ in range(20)))

    assert llm.peak_in_flight == 3
