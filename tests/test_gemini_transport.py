"""Transport pinning, including contract tests against the SDK itself.

The tests marked *contract* assert facts about ``google-genai`` itself rather
than about our code. They exist because both facts are load-bearing for every
capacity number the project will produce, and both can change under an SDK
upgrade with no diff in this repository. When one of them fails, the correct
response is to re-derive the numbers under the new behaviour -- not to relax
the assertion.

Constructing a ``genai.Client`` performs no network I/O, so these stay offline.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai import types

from llm.gemini.transport import (
    HTTPX_DEFAULT_MAX_CONNECTIONS,
    HTTPX_DEFAULT_MAX_KEEPALIVE,
    TransportConfig,
    TransportPinningError,
    assert_transport_pinned,
    build_http_options,
    live_pool_limits,
    sdk_retry_attempts,
    verify_descriptor_headroom,
)


def make_client(http_options=None):
    return genai.Client(
        vertexai=True,
        project="test-project",
        location="us-central1",
        http_options=http_options,
    )


class TestSdkContracts:
    """Facts about the vendor SDK that our measurements depend on."""

    def test_contract_sdk_does_not_retry_by_default(self):
        # google-genai 2.14.0 resolves retry_options=None to
        # stop_after_attempt(1). If this ever becomes >1, every error rate we
        # report is wrong in the same optimistic direction and measured
        # latency silently includes invisible backoff.
        assert sdk_retry_attempts(make_client()) == 1

    def test_contract_httpx_pool_defaults_are_the_documented_trap(self):
        # The default cap is 100 connections. A concurrency sweep above that
        # measures our own pool and reports an artefact as a vendor ceiling.
        client = make_client()
        assert live_pool_limits(client) == (
            HTTPX_DEFAULT_MAX_CONNECTIONS,
            HTTPX_DEFAULT_MAX_KEEPALIVE,
        )

    def test_contract_async_transport_is_httpx_not_aiohttp(self):
        # aiohttp is not a declared dependency. If it appears -- including
        # transitively -- the SDK switches transport and pools without bound
        # (TCPConnector(limit=0)), changing the measured ceiling with no code
        # change. Then this fails, which is the point.
        assert make_client()._api_client._use_aiohttp() is False, (
            "aiohttp is now importable, so the SDK has switched transport. "
            "Capacity numbers taken before and after this change are not "
            "comparable."
        )


class TestConfiguredTransport:
    def test_configured_limits_reach_the_live_pool(self):
        config = TransportConfig(max_concurrent=256)
        client = make_client(build_http_options(config))
        assert live_pool_limits(client) == (256, 256)

    def test_keepalive_defaults_to_the_concurrency_bound(self):
        # 20 keepalive slots against 100 connections forces a fresh TLS
        # handshake on most requests at high concurrency, which reads as
        # vendor slowness in the latency distribution.
        assert TransportConfig(max_concurrent=64).keepalive == 64

    def test_keepalive_can_be_overridden(self):
        assert TransportConfig(max_concurrent=64, max_keepalive=8).keepalive == 8

    def test_retry_is_pinned_off_explicitly_not_merely_by_default(self):
        options = build_http_options(TransportConfig(max_concurrent=8))
        assert options.retry_options == types.HttpRetryOptions(attempts=1)

    def test_timeout_is_converted_to_milliseconds(self):
        options = build_http_options(
            TransportConfig(max_concurrent=8, timeout_s=90.0)
        )
        assert options.timeout == 90_000

    def test_pinning_passes_when_pool_matches_config(self):
        config = TransportConfig(max_concurrent=32)
        assert_transport_pinned(make_client(build_http_options(config)), config)

    def test_zero_concurrency_is_rejected(self):
        with pytest.raises(ValueError):
            TransportConfig(max_concurrent=0)


class TestPinningFailures:
    """Each of these silently invalidates a capacity measurement."""

    def test_pool_smaller_than_concurrency_is_rejected(self):
        client = make_client()  # default pool of 100
        with pytest.raises(TransportPinningError, match="ours, not the vendor"):
            assert_transport_pinned(client, TransportConfig(max_concurrent=400))

    def test_pool_larger_than_concurrency_is_also_rejected(self):
        config = TransportConfig(max_concurrent=256)
        client = make_client(build_http_options(config))
        with pytest.raises(TransportPinningError, match="disagree"):
            assert_transport_pinned(client, TransportConfig(max_concurrent=32))

    def test_aiohttp_transport_is_rejected(self, monkeypatch):
        config = TransportConfig(max_concurrent=32)
        client = make_client(build_http_options(config))
        monkeypatch.setattr(
            client._api_client, "_use_aiohttp", lambda: True, raising=False
        )
        with pytest.raises(TransportPinningError, match="aiohttp"):
            assert_transport_pinned(client, config)

    def test_sdk_retry_enabled_is_rejected(self):
        config = TransportConfig(max_concurrent=32)
        options = build_http_options(config)
        options.retry_options = types.HttpRetryOptions(attempts=5)
        client = make_client(options)
        with pytest.raises(TransportPinningError, match="SDK retry is enabled"):
            assert_transport_pinned(client, config)

    def test_missing_internals_fail_loudly_rather_than_silently_passing(self):
        with pytest.raises(TransportPinningError, match="internal layout"):
            assert_transport_pinned(SimpleNamespace(), TransportConfig(max_concurrent=1))


class TestDescriptorHeadroom:
    """Local fd exhaustion looks exactly like vendor-side rejection."""

    def _with_fake_resource(self, monkeypatch, soft, hard=1 << 20):
        fake = SimpleNamespace(
            RLIMIT_NOFILE=7,
            RLIM_INFINITY=-1,
            getrlimit=lambda _: (soft, hard),
        )
        monkeypatch.setitem(sys.modules, "resource", fake)

    def test_warns_when_limit_is_below_what_concurrency_needs(self, monkeypatch):
        self._with_fake_resource(monkeypatch, soft=256)
        warning = verify_descriptor_headroom(TransportConfig(max_concurrent=1000))
        assert warning is not None
        assert "ulimit -n" in warning

    def test_silent_when_there_is_headroom(self, monkeypatch):
        self._with_fake_resource(monkeypatch, soft=65536)
        assert verify_descriptor_headroom(TransportConfig(max_concurrent=100)) is None

    def test_infinite_limit_is_headroom(self, monkeypatch):
        self._with_fake_resource(monkeypatch, soft=-1)
        assert verify_descriptor_headroom(TransportConfig(max_concurrent=10_000)) is None

    def test_reports_that_it_did_not_check_where_unsupported(self, monkeypatch):
        # Windows has no RLIMIT_NOFILE equivalent for sockets. Saying so is
        # honest; returning None would claim a check that never happened.
        monkeypatch.setitem(sys.modules, "resource", None)
        warning = verify_descriptor_headroom(TransportConfig(max_concurrent=100))
        assert warning is not None
        assert "not checked" in warning
