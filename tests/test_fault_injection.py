import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "fault_injection.py"
SPEC = importlib.util.spec_from_file_location("fault_injection", MODULE_PATH)
fault_injection = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(fault_injection)


async def test_retryable_fault_succeeds_on_second_attempt():
    provider = fault_injection.FaultProvider(("429", "success"), 0.01)

    status, attempts = await fault_injection.execute_with_retry(
        provider.request,
        max_attempts=3,
        request_timeout_seconds=0.01,
        base_backoff_seconds=0,
    )

    assert status == "succeeded"
    assert [attempt.outcome for attempt in attempts] == ["RateLimitError", "success"]


async def test_permanent_fault_is_not_retried():
    provider = fault_injection.FaultProvider(("401", "success"), 0.01)

    status, attempts = await fault_injection.execute_with_retry(
        provider.request,
        max_attempts=3,
        request_timeout_seconds=0.01,
        base_backoff_seconds=0,
    )

    assert status == "failed"
    assert len(attempts) == 1
    assert attempts[0].retryable is False


async def test_timeout_is_cancelled_and_retried():
    provider = fault_injection.FaultProvider(("timeout", "success"), 0.001)

    status, attempts = await fault_injection.execute_with_retry(
        provider.request,
        max_attempts=2,
        request_timeout_seconds=0.001,
        base_backoff_seconds=0,
    )

    assert status == "succeeded"
    assert attempts[0].outcome == "TimeoutError"
