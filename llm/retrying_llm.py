import asyncio
import logging
import random

from llm import LLM

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 5
_BASE_DELAY_SECONDS = 1.0


class RetryingLLM(LLM):
    def __init__(
        self,
        llm: LLM,
        max_attempts: int = _MAX_ATTEMPTS,
        base_delay_seconds: float = _BASE_DELAY_SECONDS,
    ):
        self.__llm = llm
        self.__max_attempts = max_attempts
        self.__base_delay_seconds = base_delay_seconds

    def parallelism(self):
        return self.__llm.parallelism()

    def model_name(self) -> str:
        return self.__llm.model_name()

    async def aclose(self) -> None:
        await self.__llm.aclose()

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        for attempt in range(1, self.__max_attempts + 1):
            try:
                return await self.__llm.ask_generic_question(system_prompt, question, temperature)
            except Exception as e:
                if (
                    getattr(e, "code", None) not in _RETRYABLE_STATUS_CODES
                    or attempt == self.__max_attempts
                ):
                    raise
                delay = self.__base_delay_seconds * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning(
                    "Request failed (attempt %d/%d, %s), retrying in %.2fs",
                    attempt, self.__max_attempts, e, delay,
                )
                await asyncio.sleep(delay)
