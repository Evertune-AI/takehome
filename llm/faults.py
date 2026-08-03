"""Vendor-neutral fault taxonomy.

Engine code branches on these types, never on vendor exception classes.

The Gemini mapping is status-code-based by necessity rather than by choice: the
SDK's error surface is a single ``APIError`` carrying a ``.code``, specialised
only into ``ClientError`` (4xx) and ``ServerError`` (5xx). There is no typed
"rate limited" exception to catch, so the distinction between a throttle we
should back off from and a malformed request that will fail identically forever
lives in the status code alone. Getting that mapping wrong in the permissive
direction produces a retry storm against requests that cannot succeed.
"""

from __future__ import annotations

import asyncio
import email.utils
from datetime import datetime, timezone
from typing import Any, ClassVar, Mapping

import httpx

try:  # pragma: no cover - exercised implicitly by the Gemini adapter
    from google.genai import errors as genai_errors
except ImportError:  # pragma: no cover
    genai_errors = None  # type: ignore[assignment]


class ProviderFault(Exception):
    """Base for every fault the provider layer raises.

    ``retryable`` is a property of the fault *class*, not a judgement made at
    the call site, so retry policy cannot disagree with classification.
    """

    retryable: ClassVar[bool] = False

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        retry_after_s: float | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.http_status = http_status
        self.retry_after_s = retry_after_s
        self.detail = detail

    @property
    def fault_type(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:  # pragma: no cover - debugging affordance
        return (
            f"{type(self).__name__}(status={self.http_status!r}, "
            f"retry_after_s={self.retry_after_s!r}, message={self.message!r})"
        )


class ThrottleFault(ProviderFault):
    """429. Capacity refused us at this instant; back off and retry.

    Under dynamic shared quota this signals contention in the shared regional
    pool rather than exhaustion of a per-project allowance -- there is no such
    allowance (DESIGN.md 2.2). It is still the only capacity signal we get.
    """

    retryable = True


class UpstreamFault(ProviderFault):
    """5xx. Vendor-side failure, generally transient."""

    retryable = True


class TransportFault(ProviderFault):
    """Connection, timeout, or protocol failure below the HTTP status layer."""

    retryable = True


class CredentialFault(ProviderFault):
    """401/403. Retrying cannot help and would mask a configuration error."""

    retryable = False


class MalformedRequestFault(ProviderFault):
    """400 and friends. The request is wrong; it will fail identically forever."""

    retryable = False


class DeadlineExceededFault(ProviderFault):
    """The retry policy's wall-clock budget ran out.

    Raised by :mod:`llm.retry` rather than by classification. The underlying
    fault that triggered the final backoff is attached as ``__cause__``.
    """

    retryable = False


class TerminalFault(ProviderFault):
    """Anything unrecognised.

    Deliberately not retryable: an unknown failure is not known to be safe to
    repeat, and silently retrying one is how a client turns a vendor blip into
    a self-inflicted outage.
    """

    retryable = False


# Explicit before ranged, so a specific status never falls through to the
# 4xx catch-all by accident.
_STATUS_FAULTS: dict[int, type[ProviderFault]] = {
    408: TransportFault,  # server gave up waiting on us
    429: ThrottleFault,
    499: TransportFault,  # client closed request
    401: CredentialFault,
    403: CredentialFault,
}


def parse_retry_after(headers: Mapping[str, Any] | None) -> float | None:
    """Return ``Retry-After`` in seconds, or ``None`` if absent or unparseable.

    Accepts both forms the RFC allows: delta-seconds and an HTTP-date. Whether
    this vendor sends the header on throttle responses is unverified
    (DESIGN.md appendix A), so every caller must behave correctly when it is
    absent -- this returning ``None`` is the expected case, not an error path.
    """
    if not headers:
        return None
    raw = None
    for key in headers:
        if str(key).lower() == "retry-after":
            raw = headers[key]
            break
    if raw is None:
        return None

    text = str(raw).strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass

    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def _headers_of(exc: Any) -> Mapping[str, Any] | None:
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None)


def fault_for_status(
    status: int,
    message: str,
    *,
    retry_after_s: float | None = None,
    detail: str | None = None,
) -> ProviderFault:
    """Map an HTTP status onto the taxonomy."""
    cls = _STATUS_FAULTS.get(status)
    if cls is None:
        if 500 <= status <= 599:
            cls = UpstreamFault
        elif 400 <= status <= 499:
            # Unknown 4xx: client-side by definition, so do not retry it.
            cls = MalformedRequestFault
        else:
            cls = TerminalFault
    return cls(
        message,
        http_status=status,
        retry_after_s=retry_after_s,
        detail=detail,
    )


def classify_exception(exc: BaseException) -> ProviderFault:
    """Map any exception raised by the vendor SDK onto the taxonomy.

    Already-classified faults pass through untouched so that this is safe to
    apply at more than one layer.
    """
    if isinstance(exc, ProviderFault):
        return exc

    if genai_errors is not None and isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        detail = getattr(exc, "status", None)
        retry_after = parse_retry_after(_headers_of(exc))
        if isinstance(status, int):
            return fault_for_status(
                status,
                str(exc),
                retry_after_s=retry_after,
                detail=str(detail) if detail else None,
            )
        return TerminalFault(str(exc), detail=str(detail) if detail else None)

    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return TransportFault(f"{type(exc).__name__}: {exc}")

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return TransportFault(f"{type(exc).__name__}: {exc}")

    if isinstance(exc, (ConnectionError, OSError)):
        return TransportFault(f"{type(exc).__name__}: {exc}")

    return TerminalFault(f"{type(exc).__name__}: {exc}")


__all__ = [
    "ProviderFault",
    "ThrottleFault",
    "UpstreamFault",
    "TransportFault",
    "CredentialFault",
    "MalformedRequestFault",
    "DeadlineExceededFault",
    "TerminalFault",
    "classify_exception",
    "fault_for_status",
    "parse_retry_after",
]
