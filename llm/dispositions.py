"""How a request resolved, and the classifier that decides.

Every request resolves to exactly one :class:`Disposition`. The reason this is
its own module rather than a boolean on the result is DESIGN.md 6.1: **Gemini
returns HTTP 200 for content refusal, recitation blocking, and truncation.**
Anything that treats HTTP status as the outcome records those three as
successes and feeds empty or partial text into analysis as though it were
valid data.

The subtlest case, and the one worth the most care, is ``STOP`` with empty or
short text. It looks exactly like a clean completion -- 200, no error, a finish
reason meaning "the model stopped naturally" -- but is produced when reasoning
consumed the entire output allowance. See DESIGN.md 6.2.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from .faults import (
    CredentialFault,
    DeadlineExceededFault,
    MalformedRequestFault,
    ProviderFault,
    ThrottleFault,
    TransportFault,
    UpstreamFault,
)


class Disposition(str, Enum):
    """The complete set of outcomes. Exactly one applies to any request."""

    COMPLETE = "complete"
    THROTTLED = "throttled"
    UPSTREAM_FAULT = "upstream_fault"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    LINK_FAULT = "link_fault"
    PROMPT_BLOCKED = "prompt_blocked"
    CONTENT_REFUSED = "content_refused"
    CONTENT_RECITED = "content_recited"
    CLIPPED = "clipped"
    VOID = "void"
    CREDENTIAL_FAULT = "credential_fault"
    MALFORMED_REQUEST = "malformed_request"

    def __str__(self) -> str:  # pragma: no cover - display affordance
        return self.value


#: Dispositions that mean "this record must not reach analysis as an answer".
#: ``CLIPPED`` is in here deliberately: for GEO a truncated ranking is worse
#: than an outright failure, because nothing downstream can detect it.
UNUSABLE = frozenset(
    {
        Disposition.THROTTLED,
        Disposition.UPSTREAM_FAULT,
        Disposition.DEADLINE_EXCEEDED,
        Disposition.LINK_FAULT,
        Disposition.PROMPT_BLOCKED,
        Disposition.CONTENT_REFUSED,
        Disposition.CONTENT_RECITED,
        Disposition.CLIPPED,
        Disposition.VOID,
        Disposition.CREDENTIAL_FAULT,
        Disposition.MALFORMED_REQUEST,
    }
)


_FINISH_REASON_DISPOSITIONS: dict[str, Disposition] = {
    "MAX_TOKENS": Disposition.CLIPPED,
    "SAFETY": Disposition.CONTENT_REFUSED,
    "PROHIBITED_CONTENT": Disposition.CONTENT_REFUSED,
    "BLOCKLIST": Disposition.CONTENT_REFUSED,
    "SPII": Disposition.CONTENT_REFUSED,
    "IMAGE_SAFETY": Disposition.CONTENT_REFUSED,
    "IMAGE_PROHIBITED_CONTENT": Disposition.CONTENT_REFUSED,
    "RECITATION": Disposition.CONTENT_RECITED,
    "IMAGE_RECITATION": Disposition.CONTENT_RECITED,
    "LANGUAGE": Disposition.VOID,
    "OTHER": Disposition.VOID,
    "IMAGE_OTHER": Disposition.VOID,
    "NO_IMAGE": Disposition.VOID,
    "MALFORMED_FUNCTION_CALL": Disposition.VOID,
    "UNEXPECTED_TOOL_CALL": Disposition.VOID,
    "FINISH_REASON_UNSPECIFIED": Disposition.VOID,
}

_FAULT_DISPOSITIONS: list[tuple[type[ProviderFault], Disposition]] = [
    (ThrottleFault, Disposition.THROTTLED),
    (UpstreamFault, Disposition.UPSTREAM_FAULT),
    (TransportFault, Disposition.LINK_FAULT),
    (CredentialFault, Disposition.CREDENTIAL_FAULT),
    (MalformedRequestFault, Disposition.MALFORMED_REQUEST),
    (DeadlineExceededFault, Disposition.DEADLINE_EXCEEDED),
]


def _enum_name(value: Any) -> str | None:
    """Normalise a finish/block reason to its bare name.

    The SDK may hand back an enum member or a plain string depending on whether
    the value was one it recognised, so both are accepted.
    """
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    text = str(value)
    # ``str(SomeEnum.STOP)`` can render as "FinishReason.STOP".
    return text.rsplit(".", 1)[-1] if "." in text else text


def visible_text(response: Any) -> str:
    """Concatenate the answer text, excluding reasoning.

    Parts carrying ``thought=True`` are the model's reasoning summary. They are
    billed as output but are not the answer, so including them here would both
    corrupt the text handed to analysis and defeat the length check that
    detects clipping.

    Deliberately does not use ``response.text``, which flattens every part
    regardless of provenance and warns or raises on shapes we handle here.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    chunks = [
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ]
    return "".join(chunks)


def classify_response(
    response: Any,
    *,
    min_expected_chars: int = 1,
) -> tuple[Disposition, str | None]:
    """Resolve a successful HTTP response to a disposition.

    Returns the disposition and a human-readable detail string. Only called for
    responses that reached us without raising -- faults route through
    :func:`disposition_for_fault` instead.

    ``min_expected_chars`` is the floor below which a ``STOP`` is treated as
    clipped rather than complete. It belongs to the request profile: a brand
    ranking that returns 4 characters is broken even though nothing errored.
    """
    feedback = getattr(response, "prompt_feedback", None)
    block_reason = _enum_name(getattr(feedback, "block_reason", None))
    if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
        # Input rejected before generation: no candidate exists at all. Distinct
        # from an output-side block because it is a property of the prompt
        # template, so it will recur for every request built from it.
        message = getattr(feedback, "block_reason_message", None)
        return Disposition.PROMPT_BLOCKED, message or block_reason

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return Disposition.VOID, "no candidates returned"

    finish = _enum_name(getattr(candidates[0], "finish_reason", None))
    text = visible_text(response)

    if finish in _FINISH_REASON_DISPOSITIONS:
        detail = f"finish_reason={finish}"
        if finish == "MAX_TOKENS":
            detail += f"; {len(text)} chars returned"
        return _FINISH_REASON_DISPOSITIONS[finish], detail

    if finish in (None, "STOP"):
        # The dangerous case. A STOP with no text is what a request whose
        # reasoning consumed the whole output allowance looks like: HTTP 200,
        # natural stop, nothing to analyse.
        if len(text) < max(1, min_expected_chars):
            return (
                Disposition.CLIPPED,
                f"finish_reason={finish or 'unset'} with {len(text)} chars, "
                f"below floor of {max(1, min_expected_chars)}",
            )
        return Disposition.COMPLETE, None

    return Disposition.VOID, f"unrecognised finish_reason={finish}"


def disposition_for_fault(fault: ProviderFault) -> Disposition:
    """Map a raised fault onto its disposition."""
    for cls, disposition in _FAULT_DISPOSITIONS:
        if isinstance(fault, cls):
            return disposition
    return Disposition.VOID


__all__ = [
    "Disposition",
    "UNUSABLE",
    "classify_response",
    "disposition_for_fault",
    "visible_text",
]
