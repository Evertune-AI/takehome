"""Deterministic, local fault-injection experiment for a candidate retry policy.

This script never calls an external provider. It exercises rate-limit,
transient-service, timeout, permanent, and retry-exhaustion paths and writes a
JSON report that can be reviewed alongside the live load-test results.
"""

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Awaitable, Callable


class RateLimitError(Exception):
    pass


class ServiceUnavailableError(Exception):
    pass


class AuthenticationError(Exception):
    pass


RETRYABLE_ERRORS = (RateLimitError, ServiceUnavailableError, TimeoutError)


@dataclass(frozen=True)
class Scenario:
    name: str
    steps: tuple[str, ...]
    expected_status: str
    expected_attempts: int


@dataclass
class Attempt:
    number: int
    latency_ms: float
    outcome: str
    retryable: bool
    backoff_ms: float


@dataclass
class ScenarioResult:
    name: str
    status: str
    attempts: list[Attempt]
    elapsed_ms: float
    matched_expectation: bool


SCENARIOS = (
    Scenario("rate-limit-then-success", ("429", "success"), "succeeded", 2),
    Scenario("service-unavailable-twice", ("503", "503", "success"), "succeeded", 3),
    Scenario("timeout-then-success", ("timeout", "success"), "succeeded", 2),
    Scenario("permanent-authentication-error", ("401",), "failed", 1),
    Scenario("retry-budget-exhausted", ("429", "503", "429", "success"), "failed", 3),
)


class FaultProvider:
    def __init__(self, steps: tuple[str, ...], timeout_seconds: float):
        self.steps = steps
        self.timeout_seconds = timeout_seconds
        self.calls = 0

    async def request(self) -> str:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if step == "429":
            raise RateLimitError("injected 429")
        if step == "503":
            raise ServiceUnavailableError("injected 503")
        if step == "401":
            raise AuthenticationError("injected 401")
        if step == "timeout":
            await asyncio.sleep(self.timeout_seconds * 2)
        return "synthetic success"


async def execute_with_retry(
    request: Callable[[], Awaitable[str]],
    *,
    max_attempts: int,
    request_timeout_seconds: float,
    base_backoff_seconds: float,
) -> tuple[str, list[Attempt]]:
    attempts: list[Attempt] = []
    for attempt_number in range(1, max_attempts + 1):
        started_at = time.monotonic()
        try:
            async with asyncio.timeout(request_timeout_seconds):
                await request()
        except Exception as error:
            latency_ms = (time.monotonic() - started_at) * 1000
            retryable = isinstance(error, RETRYABLE_ERRORS)
            will_retry = retryable and attempt_number < max_attempts
            backoff_seconds = base_backoff_seconds * (2 ** (attempt_number - 1)) if will_retry else 0
            attempts.append(
                Attempt(
                    number=attempt_number,
                    latency_ms=round(latency_ms, 2),
                    outcome=type(error).__name__,
                    retryable=retryable,
                    backoff_ms=round(backoff_seconds * 1000, 2),
                )
            )
            if not will_retry:
                return "failed", attempts
            await asyncio.sleep(backoff_seconds)
        else:
            attempts.append(
                Attempt(
                    number=attempt_number,
                    latency_ms=round((time.monotonic() - started_at) * 1000, 2),
                    outcome="success",
                    retryable=False,
                    backoff_ms=0,
                )
            )
            return "succeeded", attempts
    raise AssertionError("retry loop ended without a result")


async def run_experiment(args: argparse.Namespace) -> Path | None:
    if args.max_attempts <= 0:
        raise ValueError("max attempts must be positive")
    if args.request_timeout_seconds <= 0:
        raise ValueError("request timeout must be positive")
    if args.base_backoff_seconds < 0:
        raise ValueError("base backoff cannot be negative")
    plan = {
        "network_calls": False,
        "max_attempts": args.max_attempts,
        "request_timeout_seconds": args.request_timeout_seconds,
        "base_backoff_seconds": args.base_backoff_seconds,
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return None

    results: list[ScenarioResult] = []
    for scenario in SCENARIOS:
        provider = FaultProvider(scenario.steps, args.request_timeout_seconds)
        started_at = time.monotonic()
        status, attempts = await execute_with_retry(
            provider.request,
            max_attempts=args.max_attempts,
            request_timeout_seconds=args.request_timeout_seconds,
            base_backoff_seconds=args.base_backoff_seconds,
        )
        results.append(
            ScenarioResult(
                name=scenario.name,
                status=status,
                attempts=attempts,
                elapsed_ms=round((time.monotonic() - started_at) * 1000, 2),
                matched_expectation=(
                    status == scenario.expected_status
                    and len(attempts) == scenario.expected_attempts
                ),
            )
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC)
    output_path = args.results_dir / f"fault-injection-{timestamp:%Y%m%dT%H%M%SZ}.json"
    output_path.write_text(
        json.dumps(
            {
                "started_at": timestamp.isoformat(),
                "plan": plan,
                "all_expectations_met": all(result.matched_expectation for result in results),
                "results": [asdict(result) for result in results],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote results to {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--request-timeout-seconds", type=float, default=0.05)
    parser.add_argument("--base-backoff-seconds", type=float, default=0.01)
    parser.add_argument("--results-dir", type=Path, default=Path("load_results"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


if __name__ == "__main__":
    asyncio.run(run_experiment(build_parser().parse_args()))
