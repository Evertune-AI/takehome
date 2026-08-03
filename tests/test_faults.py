"""Fault classification.

The mapping is status-code-based because the SDK gives us nothing richer: one
``APIError`` type carrying a ``.code``. The distinction these tests protect is
between faults worth repeating and faults that will fail identically forever --
getting it wrong in the permissive direction produces a retry storm against
requests that cannot succeed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest
from google.genai import errors as genai_errors

from llm.faults import (
    CredentialFault,
    MalformedRequestFault,
    ProviderFault,
    TerminalFault,
    ThrottleFault,
    TransportFault,
    UpstreamFault,
    classify_exception,
    fault_for_status,
    parse_retry_after,
)


@pytest.mark.parametrize(
    "status, expected, retryable",
    [
        (429, ThrottleFault, True),
        (500, UpstreamFault, True),
        (502, UpstreamFault, True),
        (503, UpstreamFault, True),
        (504, UpstreamFault, True),
        (408, TransportFault, True),
        (499, TransportFault, True),
        (401, CredentialFault, False),
        (403, CredentialFault, False),
        (400, MalformedRequestFault, False),
        (404, MalformedRequestFault, False),
        (422, MalformedRequestFault, False),
        # An unrecognised 4xx is client-side by definition, so retrying it
        # cannot help; defaulting the other way would hammer the vendor.
        (418, MalformedRequestFault, False),
    ],
)
def test_status_maps_to_fault(status, expected, retryable):
    fault = fault_for_status(status, "boom")
    assert isinstance(fault, expected)
    assert fault.retryable is retryable
    assert fault.http_status == status


def test_unmappable_status_is_terminal_and_not_retried():
    fault = fault_for_status(199, "strange")
    assert isinstance(fault, TerminalFault)
    assert fault.retryable is False


def test_api_error_classified_by_code():
    error = genai_errors.APIError(429, {"error": {"message": "quota"}})
    fault = classify_exception(error)
    assert isinstance(fault, ThrottleFault)
    assert fault.http_status == 429


def test_api_error_retry_after_header_is_parsed():
    response = httpx.Response(429, headers={"Retry-After": "7"})
    error = genai_errors.APIError(429, {"error": {"message": "slow down"}}, response)
    fault = classify_exception(error)
    assert fault.retry_after_s == pytest.approx(7.0)


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("too slow"),
        httpx.RemoteProtocolError("bad frame"),
        asyncio.TimeoutError(),
        ConnectionResetError("peer reset"),
    ],
)
def test_transport_level_failures_are_retryable(exc):
    fault = classify_exception(exc)
    assert isinstance(fault, TransportFault)
    assert fault.retryable is True


def test_unknown_exception_is_terminal():
    fault = classify_exception(ValueError("who knows"))
    assert isinstance(fault, TerminalFault)
    assert fault.retryable is False


def test_already_classified_faults_pass_through_unchanged():
    original = ThrottleFault("throttled", http_status=429)
    assert classify_exception(original) is original


class TestRetryAfter:
    """``Retry-After`` absence is the expected case, not an error path."""

    def test_absent_header_returns_none(self):
        assert parse_retry_after({}) is None
        assert parse_retry_after(None) is None

    def test_delta_seconds(self):
        assert parse_retry_after({"Retry-After": "12"}) == pytest.approx(12.0)

    def test_header_name_is_case_insensitive(self):
        assert parse_retry_after({"retry-after": "5"}) == pytest.approx(5.0)

    def test_http_date_form(self):
        when = datetime.now(timezone.utc) + timedelta(seconds=30)
        value = parse_retry_after({"Retry-After": format_datetime(when)})
        assert value == pytest.approx(30.0, abs=2.0)

    def test_past_http_date_clamps_to_zero(self):
        when = datetime.now(timezone.utc) - timedelta(seconds=30)
        assert parse_retry_after({"Retry-After": format_datetime(when)}) == 0.0

    def test_garbage_returns_none_rather_than_raising(self):
        assert parse_retry_after({"Retry-After": "soon-ish"}) is None


def test_fault_type_is_the_class_name():
    assert ThrottleFault("x").fault_type == "ThrottleFault"
    assert issubclass(ThrottleFault, ProviderFault)
