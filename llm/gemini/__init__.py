"""Gemini 2.5 Flash on Vertex AI.

``provider``   the adapter itself
``classify``   reading a response: disposition, answer text, token counts
``faults``     mapping SDK exceptions onto the shared fault taxonomy
``transport``  pinning the async transport and sizing its connection pool
"""

from .auth import needs_refresh, refresh_credentials, resolve_credentials
from .classify import classify_response, usage_from_response, visible_text
from .faults import classify_exception
from .provider import (
    BRAND_RANKING,
    NO_THINKING_BASELINE,
    Gemini,
    PreflightReport,
    RequestProfile,
)
from .transport import (
    TransportConfig,
    TransportPinningError,
    assert_transport_pinned,
    build_http_options,
    live_pool_limits,
    sdk_retry_attempts,
    verify_descriptor_headroom,
)

__all__ = [
    "BRAND_RANKING",
    "NO_THINKING_BASELINE",
    "Gemini",
    "PreflightReport",
    "RequestProfile",
    "needs_refresh",
    "refresh_credentials",
    "resolve_credentials",
    "TransportConfig",
    "TransportPinningError",
    "assert_transport_pinned",
    "build_http_options",
    "classify_exception",
    "classify_response",
    "live_pool_limits",
    "sdk_retry_attempts",
    "usage_from_response",
    "verify_descriptor_headroom",
    "visible_text",
]
