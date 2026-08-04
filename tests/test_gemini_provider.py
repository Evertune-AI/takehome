"""The Gemini adapter.

Driven entirely through a fake client: no network, no quota spend. What is
being tested is the adapter's own behaviour -- token accounting, classification
wiring, retry integration, and the two places it could accidentally serialise
concurrent work.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from google.genai import types

from llm import LLM
from llm.dispositions import Disposition
from llm.faults import (
    MalformedRequestFault,
    ProviderFault,
    ThrottleFault,
)
from llm.gemini import BRAND_RANKING, NO_THINKING_BASELINE, Gemini, RequestProfile
from llm.retry import RetryPolicy

from conftest import FakeClient, make_response


def build(handler, **kwargs) -> Gemini:
    kwargs.setdefault("retry_policy", RetryPolicy(max_attempts=3, deadline_s=None, base_delay_s=0.0))
    return Gemini(client=FakeClient(handler), verify_transport=False, **kwargs)


def responding(response=None, **response_kwargs):
    """A handler that always returns one response."""

    async def handler(**_):
        return response if response is not None else make_response(**response_kwargs)

    return handler


class TestOutputCapSizing:
    """Reasoning and the output cap share one allowance."""

    def test_max_output_tokens_includes_the_thinking_budget(self):
        profile = RequestProfile(
            projected_output_tokens=600,
            thinking_budget=1024,
            output_margin_tokens=256,
        )
        # Sized at 600 alone, a request that thought for 1024 tokens would
        # return an empty 200 -- and truncation rates near 100% are reachable.
        assert profile.max_output_tokens == 1880

    def test_thinking_disabled_does_not_reserve_headroom(self):
        assert NO_THINKING_BASELINE.max_output_tokens == 600 + 256

    async def test_config_pins_the_thinking_budget_explicitly(self):
        seen = {}

        async def handler(**kwargs):
            seen.update(kwargs)
            return make_response()

        await build(handler).generate("q", profile=BRAND_RANKING)

        config = seen["config"]
        assert config.max_output_tokens == BRAND_RANKING.max_output_tokens
        # Left unset the model picks its own budget and runs stop being
        # comparable to one another.
        assert config.thinking_config.thinking_budget == 1024
        assert config.temperature == 0.0


class TestTokenAccounting:
    async def test_billed_output_sums_visible_and_reasoning(self):
        result = await build(
            responding(visible_tokens=612, thought_tokens=380)
        ).generate("q")

        assert result.usage.visible_output_tokens == 612
        assert result.usage.hidden_output_tokens == 380
        # The vendor bills the sum while excluding reasoning from the visible
        # count, so reading candidates_token_count alone understates spend.
        assert result.usage.billed_output_tokens == 992

    async def test_cached_input_tokens_are_recorded(self):
        # Non-zero means implicit caching touched the request, which
        # invalidates it as a latency sample.
        result = await build(responding(cached_tokens=128)).generate("q")
        assert result.usage.cached_input_tokens == 128

    async def test_traffic_type_and_model_version_are_captured(self):
        result = await build(responding()).generate("q")
        assert result.traffic_type == "ON_DEMAND"
        assert result.model_version == "gemini-2.5-flash-002"

    async def test_missing_usage_metadata_does_not_crash(self):
        response = make_response()
        response.usage_metadata = None
        result = await build(responding(response)).generate("q")
        assert result.usage.billed_output_tokens == 0


class TestDispositionWiring:
    async def test_clean_answer_is_complete(self):
        result = await build(responding()).generate("q")
        assert result.disposition is Disposition.COMPLETE
        assert result.ok is True
        assert result.answer.startswith("1. Brand A")
        assert result.http_status == 200

    async def test_empty_stop_becomes_clipped_not_complete(self):
        result = await build(
            responding(text=None, thought_text="thought hard, said nothing")
        ).generate("q", profile=BRAND_RANKING)

        assert result.disposition is Disposition.CLIPPED
        assert result.ok is False
        # Reasoning was still billed even though nothing usable came back.
        assert result.usage.billed_output_tokens > 0

    async def test_prompt_block_is_recorded_with_its_reason(self):
        result = await build(
            responding(
                text=None,
                candidates=False,
                block_reason=types.BlockedReason.PROHIBITED_CONTENT,
            )
        ).generate("q")

        assert result.disposition is Disposition.PROMPT_BLOCKED
        assert result.block_reason == "PROHIBITED_CONTENT"

    async def test_answer_text_excludes_reasoning(self):
        result = await build(
            responding(thought_text="internal deliberation", text="1. Brand A")
        ).generate("q")
        assert result.answer == "1. Brand A"


class TestFaultHandling:
    async def test_faults_become_results_rather_than_exceptions(self):
        # Every request must produce a record. Recording only successes
        # leaves no way to answer why the failures failed.
        async def handler(**_):
            raise ThrottleFault("429", http_status=429)

        result = await build(handler).generate("q")

        assert result.disposition is Disposition.THROTTLED
        assert result.fault_type == "ThrottleFault"
        assert result.http_status == 429
        assert result.answer is None
        assert result.elapsed_ms >= 0

    async def test_transient_fault_is_retried_and_attempts_recorded(self):
        state = {"calls": 0}

        async def handler(**_):
            state["calls"] += 1
            if state["calls"] < 3:
                raise ThrottleFault("429", http_status=429)
            return make_response()

        result = await build(handler).generate("q")

        assert result.disposition is Disposition.COMPLETE
        assert result.attempts == 3

    async def test_malformed_request_is_not_retried(self):
        state = {"calls": 0}

        async def handler(**_):
            state["calls"] += 1
            raise MalformedRequestFault("400", http_status=400)

        result = await build(handler).generate("q")

        assert result.disposition is Disposition.MALFORMED_REQUEST
        assert state["calls"] == 1

    async def test_unexpected_exception_is_classified_not_propagated(self):
        async def handler(**_):
            raise ValueError("something unforeseen")

        result = await build(handler).generate("q")
        assert result.disposition is Disposition.VOID


class TestConcurrency:
    async def test_requests_are_not_serialised(self):
        """Peak in-flight must equal the number launched.

        The ``==`` half is the one that matters: a ``<=`` assertion passes
        trivially even if the adapter processes every request one at a time.
        The credential refresh lock is the realistic way this could regress.
        """
        launched = 24
        state = {"inflight": 0, "peak": 0}
        release = asyncio.Event()

        async def handler(**_):
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
            try:
                await release.wait()
                return make_response()
            finally:
                state["inflight"] -= 1

        provider = build(handler)
        tasks = [
            asyncio.create_task(provider.generate(f"q{i}")) for i in range(launched)
        ]

        async def all_in_flight():
            while state["inflight"] < launched:
                await asyncio.sleep(0)

        try:
            await asyncio.wait_for(all_in_flight(), timeout=5.0)
        except asyncio.TimeoutError:  # pragma: no cover - failure path
            pytest.fail(
                f"only {state['inflight']} of {launched} requests reached the "
                "transport concurrently; the adapter is serialising work"
            )
        release.set()
        results = await asyncio.gather(*tasks)

        assert state["peak"] == launched
        assert state["peak"] <= launched
        assert all(r.ok for r in results)


class TestCredentialRefresh:
    class FakeCredentials:
        def __init__(self) -> None:
            self.valid = False
            self.expiry = None
            self.refresh_calls = 0
            self.refresh_threads: list[int] = []

        def refresh(self, request) -> None:
            self.refresh_calls += 1
            self.refresh_threads.append(threading.get_ident())
            self.valid = True

    async def test_refresh_happens_once_and_off_the_event_loop(self):
        credentials = self.FakeCredentials()
        provider = build(responding(), credentials=credentials)

        await asyncio.gather(*(provider.generate(f"q{i}") for i in range(16)))

        # Double-checked locking: a burst of expiring requests must not queue
        # one token exchange each.
        assert credentials.refresh_calls == 1
        # The refresh call blocks. On the loop thread it would stall every
        # in-flight request for its duration, appearing as an unexplained
        # periodic latency spike.
        assert credentials.refresh_threads[0] != threading.get_ident()

    async def test_valid_credentials_are_not_refreshed(self):
        credentials = self.FakeCredentials()
        credentials.valid = True
        provider = build(responding(), credentials=credentials)

        await provider.generate("q")

        assert credentials.refresh_calls == 0


class TestLegacyInterface:
    async def test_simple_response_reports_billed_output_tokens(self):
        provider = build(responding(visible_tokens=612, thought_tokens=380))

        response = await provider.ask_generic_question("sys", "q", 0.0)

        assert isinstance(response, LLM.SimpleResponse)
        assert response.input_tokens == 41
        # There is no correct single value here. Billed is chosen because
        # understating spend is the worse of the two errors -- documented on
        # the method rather than left for a reader to discover.
        assert response.output_tokens == 992

    async def test_non_answers_raise_rather_than_returning_empty_text(self):
        # SimpleResponse cannot represent a 200 that is not an answer, so the
        # alternative would be handing empty text back as a success.
        provider = build(responding(text=None))

        with pytest.raises(ProviderFault, match="clipped"):
            await provider.ask_generic_question("sys", "q", 0.0)

    async def test_temperature_argument_is_honoured(self):
        seen = {}

        async def handler(**kwargs):
            seen.update(kwargs)
            return make_response()

        await build(handler).ask_generic_question("sys", "q", 0.7)

        assert seen["config"].temperature == 0.7

    def test_parallelism_reflects_the_configured_pool(self):
        provider = build(responding(), max_concurrent=64)
        assert provider.parallelism() == 64


class TestRetryAfterIsRecorded:
    """Whether the vendor sends backoff guidance should be answerable from data.

    A 3,000-concurrency run produced the first 429s of the campaign, and the
    question "did they tell us how long to wait" could not be answered from the
    records, because the field was captured on the fault and then dropped.
    """

    async def test_retry_after_reaches_the_record(self):
        from llm.faults import ThrottleFault

        async def throttled(**_):
            raise ThrottleFault("429", http_status=429, retry_after_s=12.0)

        result = await build(throttled).generate("q")

        assert result.disposition is Disposition.THROTTLED
        assert result.retry_after_s == 12.0
        assert result.as_record()["retry_after_s"] == 12.0

    async def test_absent_guidance_is_recorded_as_absent(self):
        # Which is itself the finding: observed 429s carried none.
        from llm.faults import ThrottleFault

        async def throttled(**_):
            raise ThrottleFault("429", http_status=429)

        result = await build(throttled).generate("q")
        assert result.as_record()["retry_after_s"] is None
