"""Mapping Gemini SDK exceptions onto the shared taxonomy.

The generic layers -- transport errors, timeouts, unknown exceptions -- are
covered in ``test_faults.py``. What is specific here is ``APIError``, which is
the only error type the SDK exposes and carries its meaning entirely in a
status code.
"""

from __future__ import annotations

import httpx
import pytest
from google.genai import errors as genai_errors

from llm.faults import (
    CredentialFault,
    MalformedRequestFault,  # noqa: F401  (used in the status-mapping table)
    TerminalFault,
    ThrottleFault,
    TransportFault,
    UpstreamFault,
)
from llm.gemini.faults import classify_exception


@pytest.mark.parametrize(
    "status, expected",
    [
        (429, ThrottleFault),
        (503, UpstreamFault),
        (403, CredentialFault),
        (400, MalformedRequestFault),
    ],
)
def test_api_error_classified_by_status_code(status, expected):
    error = genai_errors.APIError(status, {"error": {"message": "boom"}})
    fault = classify_exception(error)
    assert isinstance(fault, expected)
    assert fault.http_status == status


def test_retry_after_header_is_parsed_when_present():
    response = httpx.Response(429, headers={"Retry-After": "7"})
    error = genai_errors.APIError(429, {"error": {"message": "slow down"}}, response)
    assert classify_exception(error).retry_after_s == pytest.approx(7.0)


def test_absent_retry_after_is_not_an_error():
    # Whether this vendor sends the header on throttles is unverified, so the
    # absent case must be ordinary rather than exceptional.
    error = genai_errors.APIError(429, {"error": {"message": "slow down"}})
    fault = classify_exception(error)
    assert isinstance(fault, ThrottleFault)
    assert fault.retry_after_s is None


def test_api_error_without_a_numeric_code_is_terminal():
    error = genai_errors.APIError(0, {"error": {"message": "unparseable"}})
    error.code = None  # type: ignore[assignment]
    assert isinstance(classify_exception(error), TerminalFault)


class TestGoogleAuthErrors:
    """Auth failures do not arrive as httpx errors, so they need saying.

    Credential fetch and refresh go through google-auth's own transport
    (``requests``), not the SDK's httpx client. Observed live: a connection
    reset 22 seconds into the first call of a run surfaced as
    ``google.auth.exceptions.TransportError``, which the generic classifier
    does not recognise -- so it classified as terminal and was not retried.
    """

    def test_auth_transport_error_is_retryable(self):
        from google.auth import exceptions as auth_exceptions

        fault = classify_exception(
            auth_exceptions.TransportError("('Connection aborted.', ConnectionResetError(10054))")
        )
        assert isinstance(fault, TransportFault)
        assert fault.retryable is True

    @pytest.mark.parametrize("name", ["RefreshError", "DefaultCredentialsError"])
    def test_auth_refusals_are_credential_faults_not_retried(self, name):
        # Siblings of TransportError, not subclasses, and needing the opposite
        # treatment: retrying only delays discovering ADC was never set up.
        from google.auth import exceptions as auth_exceptions

        fault = classify_exception(getattr(auth_exceptions, name)("nope"))
        assert isinstance(fault, CredentialFault)
        assert fault.retryable is False


def test_non_sdk_exceptions_fall_through_to_the_generic_classifier():
    assert isinstance(classify_exception(httpx.ConnectError("refused")), TransportFault)
    assert isinstance(classify_exception(ValueError("who knows")), TerminalFault)


def test_already_classified_faults_pass_through_unchanged():
    original = ThrottleFault("throttled", http_status=429)
    assert classify_exception(original) is original
