"""Mapping Gemini SDK exceptions onto the shared fault taxonomy.

The mapping is status-code-based by necessity rather than by choice. The SDK's
error surface is a single ``APIError`` carrying a ``.code``, specialised only
into ``ClientError`` (4xx) and ``ServerError`` (5xx). There is no typed "rate
limited" exception to catch, so the distinction between a throttle worth
backing off from and a malformed request that will fail identically forever
lives in the status code alone. Getting that wrong in the permissive direction
produces a retry storm against requests that cannot succeed.
"""

from __future__ import annotations

from typing import Any, Mapping

from google.auth import exceptions as auth_exceptions
from google.genai import errors as genai_errors

from ..faults import (
    CredentialFault,
    ProviderFault,
    TerminalFault,
    TransportFault,
    classify_exception as classify_generic,
    fault_for_status,
    parse_retry_after,
)


def _headers_of(exc: Any) -> Mapping[str, Any] | None:
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None)


def classify_exception(exc: BaseException) -> ProviderFault:
    """Classify any exception raised by the Gemini SDK.

    Vendor errors are handled first; everything else falls through to the
    vendor-neutral classifier, which covers transport failures and timeouts.
    Already-classified faults pass through untouched, so this is safe to apply
    at more than one layer.
    """
    if isinstance(exc, ProviderFault):
        return exc

    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        detail = getattr(exc, "status", None)
        if isinstance(status, int):
            return fault_for_status(
                status,
                str(exc),
                retry_after_s=parse_retry_after(_headers_of(exc)),
                detail=str(detail) if detail else None,
            )
        return TerminalFault(str(exc), detail=str(detail) if detail else None)

    if isinstance(exc, auth_exceptions.TransportError):
        # Credential fetch and refresh go through google-auth's own transport
        # (``requests``, not httpx), so a connection reset during a token
        # exchange surfaces as this rather than as anything the generic
        # classifier recognises. Observed live: a reset 22s into the first
        # call of a run, which without this clause classified as terminal and
        # was not retried -- turning a transient network blip into a lost
        # request at the least convenient moment, the very start of a batch.
        return TransportFault(f"{type(exc).__name__}: {exc}")

    if isinstance(exc, (auth_exceptions.RefreshError,
                        auth_exceptions.DefaultCredentialsError)):
        # A refusal rather than a network failure: missing, malformed or
        # rejected credentials. Sibling classes of TransportError, not
        # subclasses, so they need saying separately -- and they need the
        # opposite treatment, since retrying only delays discovering that ADC
        # was never configured.
        return CredentialFault(f"{type(exc).__name__}: {exc}")

    return classify_generic(exc)


__all__ = ["classify_exception"]
