"""Credential handling and preflight.

The behaviour under test was written in response to a live failure: with
credentials left to the SDK, the first request of a run spent 22 seconds
resolving Application Default Credentials on the event loop and then failed
with a connection reset during the token exchange.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timedelta, timezone

import pytest

from llm.faults import ProviderFault
from llm.gemini import Gemini
from llm.gemini.auth import needs_refresh

from conftest import FakeClient, make_response


class FakeCredentials:
    def __init__(self, *, valid: bool = True, expires_in_s: float | None = None) -> None:
        self.valid = valid
        self.expiry = (
            None
            if expires_in_s is None
            else datetime.now(timezone.utc) + timedelta(seconds=expires_in_s)
        )
        self.refresh_calls = 0
        self.refresh_threads: list[int] = []

    def refresh(self, request) -> None:
        self.refresh_calls += 1
        self.refresh_threads.append(threading.get_ident())
        self.valid = True
        self.expiry = datetime.now(timezone.utc) + timedelta(hours=1)


def responding(**kwargs):
    async def handler(**_):
        return make_response(**kwargs)

    return handler


class TestNeedsRefresh:
    def test_absent_credentials_need_nothing(self):
        assert needs_refresh(None) is False

    def test_invalid_credentials_need_refresh(self):
        assert needs_refresh(FakeCredentials(valid=False)) is True

    def test_valid_without_expiry_is_left_alone(self):
        assert needs_refresh(FakeCredentials(valid=True)) is False

    def test_expiring_inside_the_skew_window_is_renewed_early(self):
        # Renewing at the moment of expiry means some request in flight races
        # it and fails on a token that expired between check and use.
        assert needs_refresh(FakeCredentials(expires_in_s=60), skew_s=300) is True

    def test_comfortably_valid_is_left_alone(self):
        assert needs_refresh(FakeCredentials(expires_in_s=3600), skew_s=300) is False


class TestPreflight:
    async def test_reports_transport_and_probe(self):
        credentials = FakeCredentials()
        provider = Gemini(
            client=FakeClient(responding(text="ready")),
            credentials=credentials,
            verify_transport=False,
        )

        report = await provider.preflight()

        assert report.probe_disposition == "complete"
        assert report.model == "gemini-2.5-flash"
        assert report.total_ms >= 0

    async def test_probe_can_be_skipped(self):
        provider = Gemini(
            client=FakeClient(responding()),
            credentials=FakeCredentials(),
            verify_transport=False,
        )
        report = await provider.preflight(probe=False)
        assert report.probe_disposition is None

    async def test_probe_failure_stops_the_run_before_it_starts(self):
        # The entire point: an environment problem must surface here, not on
        # request one of a batch that has already been queued and launched.
        async def failing(**_):
            raise PermissionError("credentials rejected")

        provider = Gemini(
            client=FakeClient(failing),
            credentials=FakeCredentials(),
            verify_transport=False,
        )

        with pytest.raises(ProviderFault, match="preflight probe failed"):
            await provider.preflight()

    async def test_expiring_credentials_are_refreshed_off_the_loop(self):
        credentials = FakeCredentials(valid=False)
        provider = Gemini(
            client=FakeClient(responding()),
            credentials=credentials,
            verify_transport=False,
        )

        await provider.preflight(probe=False)

        assert credentials.refresh_calls == 1
        # A blocking call on the loop thread stalls every in-flight request
        # for the duration of the token exchange.
        assert credentials.refresh_threads[0] != threading.get_ident()

    async def test_probe_is_cheap(self):
        seen = {}

        async def handler(**kwargs):
            seen.update(kwargs)
            return make_response(text="ready")

        provider = Gemini(
            client=FakeClient(handler),
            credentials=FakeCredentials(),
            verify_transport=False,
        )
        await provider.preflight()

        config = seen["config"]
        assert config.thinking_config.thinking_budget == 0
        assert config.max_output_tokens <= 64


class TestMidRunRefresh:
    async def test_refresh_happens_once_under_concurrency(self):
        credentials = FakeCredentials(valid=False)
        provider = Gemini(
            client=FakeClient(responding()),
            credentials=credentials,
            verify_transport=False,
        )

        await asyncio.gather(*(provider.generate(f"q{i}") for i in range(16)))

        # Double-checked locking: a burst of simultaneously-expiring requests
        # must not queue one token exchange each.
        assert credentials.refresh_calls == 1

    async def test_valid_credentials_cost_nothing_per_request(self):
        credentials = FakeCredentials(expires_in_s=3600)
        provider = Gemini(
            client=FakeClient(responding()),
            credentials=credentials,
            verify_transport=False,
        )

        await asyncio.gather(*(provider.generate(f"q{i}") for i in range(8)))

        assert credentials.refresh_calls == 0
