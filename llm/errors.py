class LLMError(Exception):
    """Base exception for all LLM provider errors."""

    def __init__(self, message: str, provider: str):
        self.provider = provider
        super().__init__(message)


class LLMRateLimitError(LLMError):
    """The provider rejected the request due to rate or quota limits."""


class LLMInvalidRequestError(LLMError):
    """The request was malformed or contained invalid parameters."""


class LLMAuthenticationError(LLMError):
    """Credentials are missing, expired, or lack permission."""


class LLMServerError(LLMError):
    """The provider returned a server-side error (5xx / transient)."""
