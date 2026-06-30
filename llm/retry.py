import asyncio
import random

from llm.errors import LLMRateLimitError, LLMServerError

RETRYABLE = (LLMRateLimitError, LLMServerError)

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_S = 1.0
DEFAULT_MAX_DELAY_S = 30.0


async def with_retries(
    fn,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay_s: float = DEFAULT_BASE_DELAY_S,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
):
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except RETRYABLE as e:
            last_error = e
            if attempt == max_retries:
                break
            delay = min(base_delay_s * (2 ** attempt), max_delay_s)
            jitter = random.uniform(0, delay * 0.5)
            await asyncio.sleep(delay + jitter)
    raise last_error
