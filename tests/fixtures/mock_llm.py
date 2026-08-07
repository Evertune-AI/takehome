from llm import LLM
from tests.fixtures.mock_llm_provider import MockLLMProvider, RateLimitError
import asyncio
import random


class MockLLM(LLM):

    def __init__(
        self,
        rpm_limit: int = 4_000_000,
        tpm_limit: int = 10_000_000,
        latency_step: float = 0.05,
    ):
        self._mock_llm_provider = MockLLMProvider(
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            simulated_latency_per_step=latency_step,
        )
        self._mock_api_key = "mock-api-key"
        self._base_delay_seconds = 1
        self._max_delay_seconds = 30
        self._max_retries = 5

    async def ask_generic_question(
        self, simple_request: LLM.SimpleRequest
    ) -> LLM.SimpleResponse:
        exception = None
        for attempt in range(self._max_retries + 1):
            try:
                return await self._mock_llm_provider.answer_question(
                    system_prompt=simple_request.system_prompt,
                    question=simple_request.question,
                    api_key=self._mock_api_key,
                )
            except RateLimitError as e:
                exception = e
                if attempt == self._max_retries:
                    break

                backoff = min(
                    self._base_delay_seconds * (2**attempt), self._max_delay_seconds
                )
                jitter = random.uniform(0, backoff * 0.1)
                await asyncio.sleep(backoff + jitter)

        assert exception is not None
        raise exception
