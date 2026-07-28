from unittest.mock import AsyncMock, patch

import pytest

from llm import LLM
from llm.retrying_llm import RetryingLLM


class _CodedError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(f"error code={code}")


class FakeLLM(LLM):
    def __init__(self, side_effects, parallelism_value=42):
        self._side_effects = list(side_effects)
        self._parallelism_value = parallelism_value
        self.call_count = 0

    def parallelism(self):
        return self._parallelism_value

    async def ask_generic_question(self, system_prompt, question, temperature):
        self.call_count += 1
        effect = self._side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


@pytest.mark.asyncio
async def test_retries_transient_error_then_succeeds():
    success = LLM.SimpleResponse(answer="ok", input_tokens=1, output_tokens=1)
    fake = FakeLLM([_CodedError(503), _CodedError(503), success])
    retrying = RetryingLLM(fake, base_delay_seconds=0)

    with patch("llm.retrying_llm.asyncio.sleep", new=AsyncMock()) as mock_sleep:
        result = await retrying.ask_generic_question("sys", "q", 0.0)

    assert result.answer == "ok"
    assert fake.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.asyncio
async def test_does_not_retry_non_retryable_error():
    fake = FakeLLM([_CodedError(400)])
    retrying = RetryingLLM(fake, base_delay_seconds=0)

    with pytest.raises(_CodedError):
        await retrying.ask_generic_question("sys", "q", 0.0)

    assert fake.call_count == 1


@pytest.mark.asyncio
async def test_gives_up_after_max_attempts():
    fake = FakeLLM([_CodedError(503)] * 10)
    retrying = RetryingLLM(fake, max_attempts=3, base_delay_seconds=0)

    with patch("llm.retrying_llm.asyncio.sleep", new=AsyncMock()):
        with pytest.raises(_CodedError):
            await retrying.ask_generic_question("sys", "q", 0.0)

    assert fake.call_count == 3
