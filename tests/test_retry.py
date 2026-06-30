from unittest.mock import AsyncMock, patch

import pytest

from llm.errors import (
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServerError,
)
from llm.retry import with_retries


async def test_returns_on_first_success():
    fn = AsyncMock(return_value="ok")
    result = await with_retries(fn)
    assert result == "ok"
    assert fn.call_count == 1


@patch("llm.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_rate_limit_then_succeeds(mock_sleep):
    fn = AsyncMock(
        side_effect=[LLMRateLimitError("limited", "test"), "ok"]
    )
    result = await with_retries(fn, max_retries=2)
    assert result == "ok"
    assert fn.call_count == 2
    assert mock_sleep.call_count == 1


@patch("llm.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_server_error_then_succeeds(mock_sleep):
    fn = AsyncMock(
        side_effect=[LLMServerError("503", "test"), "ok"]
    )
    result = await with_retries(fn, max_retries=2)
    assert result == "ok"
    assert fn.call_count == 2


async def test_does_not_retry_invalid_request():
    fn = AsyncMock(side_effect=LLMInvalidRequestError("bad", "test"))
    with pytest.raises(LLMInvalidRequestError):
        await with_retries(fn, max_retries=3)
    assert fn.call_count == 1


@patch("llm.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_exhausts_retries_and_raises_last_error(mock_sleep):
    error = LLMRateLimitError("limited", "test")
    fn = AsyncMock(side_effect=error)
    with pytest.raises(LLMRateLimitError) as exc_info:
        await with_retries(fn, max_retries=2)
    assert exc_info.value is error
    assert fn.call_count == 3  # initial + 2 retries


@patch("llm.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_backoff_increases_exponentially(mock_sleep):
    fn = AsyncMock(
        side_effect=[
            LLMServerError("503", "test"),
            LLMServerError("503", "test"),
            LLMServerError("503", "test"),
            "ok",
        ]
    )
    await with_retries(fn, max_retries=3, base_delay_s=1.0)
    assert mock_sleep.call_count == 3
    delays = [call.args[0] for call in mock_sleep.call_args_list]
    # base delays are 1, 2, 4 seconds + jitter (up to 50% of delay)
    assert 1.0 <= delays[0] <= 1.5
    assert 2.0 <= delays[1] <= 3.0
    assert 4.0 <= delays[2] <= 6.0


@patch("llm.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_delay_capped_at_max(mock_sleep):
    fn = AsyncMock(
        side_effect=[LLMServerError("503", "test"), "ok"]
    )
    await with_retries(fn, max_retries=1, base_delay_s=100.0, max_delay_s=5.0)
    delay = mock_sleep.call_args.args[0]
    # max_delay_s=5.0 + up to 50% jitter = max 7.5
    assert delay <= 7.5


async def test_zero_retries_means_no_retry():
    fn = AsyncMock(side_effect=LLMServerError("503", "test"))
    with pytest.raises(LLMServerError):
        await with_retries(fn, max_retries=0)
    assert fn.call_count == 1
