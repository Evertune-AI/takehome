"""Error taxonomy shared across providers.

The point of this module is a single question every caller and every retry loop
needs answered: *should I try again?* Vendors answer it with wildly different
exception hierarchies, so each provider maps its own failures onto these three
classes and nothing above the provider layer imports a vendor SDK's exceptions.
"""

from __future__ import annotations

from llm.types import FinishReason


class LLMError(Exception):
    """Base for every error this layer raises."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        """Create an error, optionally carrying the HTTP status that caused it."""
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class RetryableError(LLMError):
    """Transient. Back off and try again.

    Covers 429 (dynamic shared quota exhaustion), 5xx, and transport timeouts.
    `retry_after` carries the server's own guidance when it sends any; honoring
    it beats guessing with pure exponential backoff.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Create a retryable error, optionally with the server's `Retry-After`."""
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class TerminalError(LLMError):
    """Permanent. Retrying will fail identically and only wastes quota.

    Bad requests, auth failures, missing models. Retrying these is how a
    misconfigured deploy turns into a self-inflicted outage.
    """


class ContentBlockedError(LLMError):
    """The model returned no usable text for a content-policy reason.

    Note this is *not* raised by `complete()`. A safety block is a legitimate
    model outcome, not a transport failure, so it comes back as a `Completion`
    with `answer=None` and a `BLOCKED` finish reason. This exception exists for
    `Completion.text`, which is the opt-in strict accessor.
    """

    def __init__(self, message: str, *, finish_reason: FinishReason | None = None) -> None:
        """Create a content-block error, optionally carrying the finish reason."""
        super().__init__(message)
        self.finish_reason = finish_reason
