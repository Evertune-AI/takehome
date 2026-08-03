"""Credential resolution, done once and up front rather than mid-run.

The problem this exists to solve was observed live. With no credentials passed,
the SDK resolves Application Default Credentials lazily, inside the first
request, on the event loop. That first call took **22 seconds and then failed**
with a connection reset during the token exchange.

Three separate things go wrong when authentication happens lazily:

1. **It fails at the worst moment.** A run that dies on request one has already
   been queued, configured and launched. Whatever is wrong with the environment
   should be discovered before any of that.
2. **It blocks the event loop.** ``google.auth`` uses ``requests``, which is
   synchronous. Every task already in flight stalls for the duration of a
   token exchange, which surfaces as an unexplained latency spike rather than
   as anything obviously auth-related.
3. **It contaminates the first measurement.** A latency sample that silently
   includes a token exchange is not a sample of the thing being measured, and
   it lands in the first level of a sweep -- exactly where a baseline is taken.

The fix is a preflight: resolve and refresh off the event loop, verify the
transport, optionally probe the model, and only then start the run.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import google.auth
from google.auth.transport.requests import Request

#: Vertex AI accepts the general cloud-platform scope.
DEFAULT_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/cloud-platform",)

#: Refresh a token this far ahead of expiry, so no request races it.
CREDENTIAL_SKEW_S = 300.0


async def resolve_credentials(
    *, scopes: Sequence[str] = DEFAULT_SCOPES
) -> tuple[Any, str | None]:
    """Resolve Application Default Credentials without blocking the loop.

    Returns the credentials and the project they imply, which may be ``None``
    when the environment does not supply one.
    """
    return await asyncio.to_thread(google.auth.default, scopes=list(scopes))


async def refresh_credentials(credentials: Any) -> None:
    """Refresh a token off the event loop."""
    await asyncio.to_thread(credentials.refresh, Request())


def needs_refresh(credentials: Any, *, skew_s: float = CREDENTIAL_SKEW_S) -> bool:
    """Whether a token is absent, expired, or close enough to expiry to renew."""
    if credentials is None:
        return False
    if not getattr(credentials, "valid", False):
        return True
    expiry = getattr(credentials, "expiry", None)
    if expiry is None:
        return False

    from datetime import datetime, timezone

    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return (expiry - datetime.now(timezone.utc)).total_seconds() <= skew_s


__all__ = [
    "CREDENTIAL_SKEW_S",
    "DEFAULT_SCOPES",
    "needs_refresh",
    "refresh_credentials",
    "resolve_credentials",
]
