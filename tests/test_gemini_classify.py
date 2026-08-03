"""Reading a Gemini response.

The failure this module exists to prevent: **Gemini returns HTTP 200 for
content refusal, recitation blocking, and truncation.** Anything keying on HTTP
status records all three as successes, and empty or partial text reaches
analysis as valid data. For GEO a truncated ranking is worse than an outright
failure -- it skews mention counts in a direction nothing downstream can
detect.

The shared vocabulary these map onto, and the fault-to-disposition mapping, are
tested in ``test_dispositions_common`` at the bottom of this file only where
they interact; the vocabulary itself carries no vendor knowledge.
"""

from __future__ import annotations

import pytest
from google.genai import types

from llm.dispositions import UNUSABLE, Disposition, disposition_for_fault
from llm.faults import (
    CredentialFault,
    DeadlineExceededFault,
    MalformedRequestFault,
    TerminalFault,
    ThrottleFault,
    TransportFault,
    UpstreamFault,
)
from llm.gemini.classify import classify_response, usage_from_response, visible_text

from conftest import make_response


class TestTheHttp200FailureClass:
    """Each of these arrives looking exactly like a success."""

    def test_stop_with_empty_text_is_clipped_not_complete(self):
        # The signature of reasoning consuming the entire output allowance:
        # 200, STOP, nothing to analyse. The single most important assertion
        # in this file.
        response = make_response(text=None, finish_reason=types.FinishReason.STOP)
        disposition, detail = classify_response(response)
        assert disposition is Disposition.CLIPPED
        assert "0 chars" in detail

    def test_stop_below_expected_length_is_clipped(self):
        response = make_response(text="1. Bra")
        disposition, _ = classify_response(response, min_expected_chars=32)
        assert disposition is Disposition.CLIPPED

    def test_stop_with_a_real_answer_is_complete(self):
        response = make_response(text="x" * 64)
        disposition, detail = classify_response(response, min_expected_chars=32)
        assert disposition is Disposition.COMPLETE
        assert detail is None

    def test_max_tokens_is_clipped(self):
        response = make_response(
            text="1. Brand A 2. Bra", finish_reason=types.FinishReason.MAX_TOKENS
        )
        disposition, detail = classify_response(response)
        assert disposition is Disposition.CLIPPED
        assert "MAX_TOKENS" in detail

    def test_safety_block_is_refused(self):
        response = make_response(text=None, finish_reason=types.FinishReason.SAFETY)
        assert classify_response(response)[0] is Disposition.CONTENT_REFUSED

    def test_recitation_is_its_own_disposition(self):
        response = make_response(
            text=None, finish_reason=types.FinishReason.RECITATION
        )
        assert classify_response(response)[0] is Disposition.CONTENT_RECITED


class TestPromptVersusOutputBlocks:
    """Different surfaces, different remedies, so different dispositions.

    An input block is a property of the prompt template and will recur for
    every request built from it; an output block is per-response and often
    transient. Collapsing them hides a systematic template defect inside what
    looks like a tolerable background refusal rate.
    """

    def test_prompt_block_takes_precedence_and_is_distinct(self):
        response = make_response(
            text=None,
            candidates=False,
            block_reason=types.BlockedReason.PROHIBITED_CONTENT,
        )
        disposition, detail = classify_response(response)
        assert disposition is Disposition.PROMPT_BLOCKED
        assert detail == "PROHIBITED_CONTENT"

    def test_unspecified_block_reason_is_not_treated_as_a_block(self):
        response = make_response(
            block_reason=types.BlockedReason.BLOCKED_REASON_UNSPECIFIED
        )
        assert classify_response(response)[0] is Disposition.COMPLETE

    def test_no_candidates_is_void(self):
        response = make_response(candidates=False)
        disposition, detail = classify_response(response)
        assert disposition is Disposition.VOID
        assert "no candidates" in detail


class TestReasoningParts:
    """Thought parts are billed output but are not the answer."""

    def test_thought_parts_excluded_from_visible_text(self):
        response = make_response(
            thought_text="Let me consider each brand in turn...",
            text="1. Brand A",
        )
        assert visible_text(response) == "1. Brand A"

    def test_reasoning_alone_does_not_satisfy_the_length_floor(self):
        # Otherwise a response that thought at length and then said nothing
        # would classify as complete -- the exact failure mode this guards.
        response = make_response(thought_text="x" * 500, text=None)
        assert classify_response(response, min_expected_chars=32)[0] is (
            Disposition.CLIPPED
        )


def test_every_sdk_finish_reason_is_classified():
    """Exhaustiveness: a new SDK finish reason must not fall through silently.

    Without this, an SDK upgrade introducing a reason we do not handle would
    quietly classify it and we would find out from the data, not the tests.
    """
    unhandled = []
    for reason in types.FinishReason:
        response = make_response(text="x" * 64, finish_reason=reason)
        disposition, detail = classify_response(response, min_expected_chars=32)
        if detail and "unrecognised" in detail:
            unhandled.append(reason.name)
    assert not unhandled, f"unclassified finish reasons: {unhandled}"


@pytest.mark.parametrize(
    "fault, expected",
    [
        (ThrottleFault("t"), Disposition.THROTTLED),
        (UpstreamFault("u"), Disposition.UPSTREAM_FAULT),
        (TransportFault("x"), Disposition.LINK_FAULT),
        (CredentialFault("c"), Disposition.CREDENTIAL_FAULT),
        (MalformedRequestFault("m"), Disposition.MALFORMED_REQUEST),
        (DeadlineExceededFault("d"), Disposition.DEADLINE_EXCEEDED),
        (TerminalFault("?"), Disposition.VOID),
    ],
)
def test_faults_map_to_dispositions(fault, expected):
    assert disposition_for_fault(fault) is expected


def test_clipped_counts_as_unusable():
    # Not an operational warning: a truncated ranking that reaches analysis is
    # worse than one that never arrived.
    assert Disposition.CLIPPED in UNUSABLE
    assert Disposition.COMPLETE not in UNUSABLE
    assert len(UNUSABLE) == len(list(Disposition)) - 1
