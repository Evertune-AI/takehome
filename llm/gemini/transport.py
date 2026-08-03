"""Transport pinning: make the connection pool ours, and prove it.

This is the highest-risk configuration in the provider layer, because every way
it goes wrong is silent. Verified against ``google-genai==2.14.0``:

* The SDK picks its async transport at client construction -- ``aiohttp`` if
  that package is importable, otherwise ``httpx``.
* The two ship **different** pool ceilings. ``aiohttp`` is constructed with
  ``TCPConnector(limit=0)``, unbounded. ``httpx.AsyncClient`` defaults to
  ``max_connections=100, max_keepalive_connections=20``.
* ``aiohttp`` is not currently installed, so we are on the httpx path and
  capped at 100 concurrent requests regardless of what the regulator permits.

Two consequences drive everything in this module. A concurrency sweep above 100
on the default configuration measures our own pool rather than the vendor, and
reports an artefact as a capacity finding. And installing ``aiohttp`` for any
unrelated reason -- including as somebody else's transitive dependency --
removes that cap with no code change and no diff to review.

So the pool is sized from config, and the transport choice is asserted rather
than inherited. ``assert_transport_pinned`` reaches into SDK internals to do
it; that is deliberate. If a version bump moves those attributes the assertion
fails loudly at startup, which is the entire point: the alternative is
discovering it from a capacity number that quietly meant nothing.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import httpx
from google.genai import types

#: Defaults the SDK would apply on the httpx path if we passed nothing.
#: Recorded so tests can assert we actually moved off them.
HTTPX_DEFAULT_MAX_CONNECTIONS = 100
HTTPX_DEFAULT_MAX_KEEPALIVE = 20

#: File descriptors assumed consumed per in-flight request, plus slack for
#: sockets in TIME_WAIT, log files, and the interpreter's own handles.
_FDS_PER_CONNECTION = 2
_FD_SLACK = 128


class TransportPinningError(RuntimeError):
    """The live client does not match the transport we configured."""


@dataclass(frozen=True, slots=True)
class TransportConfig:
    """The pool shape we intend, derived from the concurrency bound."""

    max_concurrent: int
    max_keepalive: int | None = None
    timeout_s: float | None = 600.0

    def __post_init__(self) -> None:
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

    @property
    def keepalive(self) -> int:
        """Keepalive slots, defaulting to one per allowed connection.

        The SDK default of 20 keepalive slots against 100 connections means
        most requests at high concurrency pay a fresh TLS handshake, which
        shows up as latency and local CPU and is easily misread as vendor
        slowness. Sizing keepalive to the concurrency bound removes that.
        """
        return self.max_concurrent if self.max_keepalive is None else self.max_keepalive

    def limits(self) -> httpx.Limits:
        return httpx.Limits(
            max_connections=self.max_concurrent,
            max_keepalive_connections=self.keepalive,
        )


def build_http_options(config: TransportConfig) -> types.HttpOptions:
    """Build ``HttpOptions`` with the pool sized and SDK retries pinned off.

    ``retry_options`` is set explicitly even though ``None`` already resolves
    to a single attempt in 2.14.0. The risk being defended against is not
    today's default but an upgrade changing it: a silent SDK retry layer makes
    every error metric wrong in the same optimistic direction and folds
    invisible backoff into measured latency.
    """
    return types.HttpOptions(
        async_client_args={"limits": config.limits()},
        retry_options=types.HttpRetryOptions(attempts=1),
        # The SDK takes milliseconds.
        timeout=None if config.timeout_s is None else int(config.timeout_s * 1000),
    )


def _api_client(client: Any) -> Any:
    api_client = getattr(client, "_api_client", None)
    if api_client is None:
        raise TransportPinningError(
            "client has no _api_client attribute; the SDK's internal layout "
            "has changed and transport pinning can no longer be verified"
        )
    return api_client


def live_pool_limits(client: Any) -> tuple[int | None, int | None]:
    """Read the connection pool actually in force, or ``(None, None)``.

    Returns ``None`` values when a custom transport is installed (as in tests),
    since such a transport carries its own pooling.
    """
    api_client = _api_client(client)
    httpx_client = getattr(api_client, "_async_httpx_client", None)
    pool = getattr(getattr(httpx_client, "_transport", None), "_pool", None)
    if pool is None:
        return None, None
    return (
        getattr(pool, "_max_connections", None),
        getattr(pool, "_max_keepalive_connections", None),
    )


def sdk_retry_attempts(client: Any) -> int | None:
    """Read the SDK's own retry attempt cap. ``1`` means no retries."""
    api_client = _api_client(client)
    stop = getattr(getattr(api_client, "_async_retry", None), "stop", None)
    return getattr(stop, "max_attempt_number", None)


def assert_transport_pinned(client: Any, config: TransportConfig) -> None:
    """Fail fast if the live client is not the one we configured.

    Checks three things, each of which silently invalidates capacity numbers:
    that we are on the transport we think we are, that the pool is the size we
    asked for, and that the SDK is not retrying underneath us.
    """
    api_client = _api_client(client)

    uses_aiohttp = getattr(api_client, "_use_aiohttp", None)
    if callable(uses_aiohttp) and uses_aiohttp():
        raise TransportPinningError(
            "SDK selected the aiohttp transport, which ignores the httpx "
            "limits configured here and pools without bound "
            "(TCPConnector(limit=0)). Any capacity measurement taken now is "
            "against a different transport than the one this run was "
            "configured for. Uninstall aiohttp, or pin it deliberately and "
            "update TransportConfig to size its connector."
        )

    attempts = sdk_retry_attempts(client)
    if attempts is not None and attempts != 1:
        raise TransportPinningError(
            f"SDK retry is enabled (max_attempt_number={attempts}). Retries "
            "handled below our instrumentation make error rates and latency "
            "silently wrong."
        )

    max_connections, keepalive = live_pool_limits(client)
    if max_connections is None:
        return  # custom transport; nothing of ours to verify

    if max_connections != config.max_concurrent:
        raise TransportPinningError(
            f"connection pool allows {max_connections} but concurrency is "
            f"configured at {config.max_concurrent}. "
            + (
                "The pool would cap the run below its configured concurrency, "
                "so the ceiling measured would be ours, not the vendor's."
                if max_connections < config.max_concurrent
                else "Pool and regulator disagree; one of them is not being "
                "configured from the run config."
            )
        )

    if keepalive is not None and keepalive != config.keepalive:
        raise TransportPinningError(
            f"keepalive slots are {keepalive}, expected {config.keepalive}"
        )


def verify_descriptor_headroom(config: TransportConfig) -> str | None:
    """Warn if configured concurrency could exhaust the fd limit.

    Returns a warning message, or ``None`` when there is headroom. Local
    descriptor exhaustion presents as a storm of connection errors that looks
    almost exactly like vendor-side rejection, so the cheapest possible defence
    is checking the arithmetic before the run rather than diagnosing it after.

    POSIX only. Windows has no ``RLIMIT_NOFILE`` equivalent for sockets -- its
    limits are per-handle-table and effectively far higher -- so this reports
    that it did not check rather than pretending to have passed.
    """
    needed = config.max_concurrent * _FDS_PER_CONNECTION + _FD_SLACK

    try:
        import resource
    except ImportError:
        return (
            f"descriptor headroom not checked on {sys.platform}: no "
            f"RLIMIT_NOFILE equivalent. Concurrency {config.max_concurrent} "
            f"would need roughly {needed} descriptors on a POSIX host."
        )

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= needed:
        return None
    return (
        f"file descriptor limit is {soft} (hard {hard}) but concurrency "
        f"{config.max_concurrent} needs roughly {needed}. Expect connection "
        f"failures that resemble vendor rejection. Raise with `ulimit -n`."
    )


__all__ = [
    "HTTPX_DEFAULT_MAX_CONNECTIONS",
    "HTTPX_DEFAULT_MAX_KEEPALIVE",
    "TransportConfig",
    "TransportPinningError",
    "assert_transport_pinned",
    "build_http_options",
    "live_pool_limits",
    "sdk_retry_attempts",
    "verify_descriptor_headroom",
]
