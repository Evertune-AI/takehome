from dataclasses import dataclass
import threading
from collections import deque
import time
from llm.llm import LLM
import random
import asyncio


class RateLimitError(Exception):
    """Mirrors a rate limit error on a real API"""

    def __init__(self, message):
        super().__init__(message)


@dataclass
class RequestRecord:
    timestamp: float
    tokens: int


class _QuotaBucket:
    """Tracks Requests per minute and tokens per minute"""

    def __init__(self, rpm_limit: int, tpm_limit: int):
        self._request_log: deque[RequestRecord] = deque()
        self._token_count = 0
        self._lock = threading.Lock()
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit

    def _prune_old_entries(self, timestamp: float):
        cutoff = timestamp - 60
        while self._request_log and self._request_log[0].timestamp < cutoff:
            record = self._request_log.popleft()
            self._token_count -= record.tokens

    def reserve_quota(self, tokens: int):
        with self._lock:
            now = time.monotonic()
            self._prune_old_entries(now)

            current_requests = len(self._request_log) + 1
            current_tokens = self._token_count + tokens

            if current_requests > self.rpm_limit:
                raise RateLimitError(f"RPM limit exceeded ({self.rpm_limit}/min)")
            if current_tokens > self.tpm_limit:
                raise RateLimitError(f"TPM limit exceeded ({self.tpm_limit}/min)")

            record = RequestRecord(timestamp=now, tokens=tokens)
            self._request_log.append(record)
            self._token_count += tokens
            return record

    def reconcile_quota(self, record: RequestRecord, actual_tokens: int):
        with self._lock:
            delta = actual_tokens - record.tokens
            record.tokens = actual_tokens
            self._token_count += delta


class MockLLMProvider:
    def __init__(
        self,
        rpm_limit: int = 4_000_000,
        tpm_limit: int = 10_000_000,
        simulated_latency_per_step: float = 0.05,
    ):
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.simulated_latency_per_step = simulated_latency_per_step
        self._quota_buckets: dict[str, _QuotaBucket] = {}
        self._quota_buckets_lock = threading.Lock()

    def _get_quota_bucket(self, key: str) -> _QuotaBucket:
        bucket = self._quota_buckets.get(key)
        if bucket is not None:
            return bucket
        with self._quota_buckets_lock:
            bucket = self._quota_buckets.get(key)
            if bucket is None:
                bucket = _QuotaBucket(
                    rpm_limit=self.rpm_limit, tpm_limit=self.tpm_limit
                )
                self._quota_buckets[key] = bucket
            return bucket

    def _estimate_input_tokens(self, system_prompt: str, question: str) -> int:
        return (len(system_prompt) + len(question)) // 4

    def _simulate_output_tokens(self, input_tokens: int) -> int:
        return max(int(input_tokens * random.uniform(50, 100)), 1)

    async def answer_question(
        self, system_prompt: str, question: str, api_key: str
    ) -> LLM.SimpleResponse:
        input_tokens = self._estimate_input_tokens(
            system_prompt=system_prompt, question=question
        )
        estimated_output_tokens = input_tokens * 2
        reserved_tokens = input_tokens + estimated_output_tokens

        quota_bucket = self._get_quota_bucket(api_key)
        record = quota_bucket.reserve_quota(reserved_tokens)

        actual_output_tokens = self._simulate_output_tokens(input_tokens=input_tokens)
        latency = actual_output_tokens * self.simulated_latency_per_step

        await asyncio.sleep(latency)

        actual_total_tokens = input_tokens + actual_output_tokens
        quota_bucket.reconcile_quota(record=record, actual_tokens=actual_total_tokens)

        return LLM.SimpleResponse(
            answer="Mock answer",
            input_tokens=input_tokens,
            output_tokens=actual_output_tokens,
        )
