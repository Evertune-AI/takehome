"""Reading a Gemini response: what happened, and what it cost.

This is where the vendor-specific reasoning lives -- which finish reasons mean
what, which parts of a response are the answer, and where the token counts
come from. The vocabulary it maps onto (:class:`llm.dispositions.Disposition`)
is shared; the interpretation is not.

The subtlest case, and the one worth the most care, is ``STOP`` with empty or
short text. It looks exactly like a clean completion -- 200, no error, a finish
reason meaning "the model stopped naturally" -- but is what a request whose
reasoning consumed the entire output allowance returns.
"""

from __future__ import annotations

from typing import Any

from ..dispositions import Disposition
from ..result import TokenUsage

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


def enum_name(value: Any) -> str | None:
    """Normalise a finish/block reason to its bare name.

    The SDK may hand back an enum member or a plain string depending on
    whether the value was one it recognised, so both are accepted.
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
    regardless of provenance and warns or raises on shapes handled here.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )


def usage_from_response(response: Any) -> TokenUsage:
    """Read token counts, tolerating absent fields.

    Every count is optional in the response and several are ``None`` on error
    paths, so each is coerced rather than assumed. ``thoughts_token_count`` is
    kept apart from ``candidates_token_count`` because the vendor bills their
    sum while excluding reasoning from the visible count -- reading either one
    alone as "output tokens" is wrong in a different direction.
    """
    usage = getattr(response, "usage_metadata", None)

    def count(name: str) -> int:
        value = getattr(usage, name, None) if usage is not None else None
        return int(value) if isinstance(value, (int, float)) else 0

    return TokenUsage(
        input_tokens=count("prompt_token_count"),
        cached_input_tokens=count("cached_content_token_count"),
        visible_output_tokens=count("candidates_token_count"),
        hidden_output_tokens=count("thoughts_token_count"),
    )


def finish_reason_of(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    return enum_name(getattr(candidates[0], "finish_reason", None))


def block_reason_of(response: Any) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    return enum_name(getattr(feedback, "block_reason", None))


def traffic_type_of(response: Any) -> str | None:
    usage = getattr(response, "usage_metadata", None)
    return enum_name(getattr(usage, "traffic_type", None))


def classify_response(
    response: Any,
    *,
    min_expected_chars: int = 1,
) -> tuple[Disposition, str | None]:
    """Resolve a successful HTTP response to a disposition.

    Returns the disposition and a human-readable detail string. Only called for
    responses that reached us without raising -- faults route through
    :func:`llm.dispositions.disposition_for_fault` instead.

    ``min_expected_chars`` is the floor below which a ``STOP`` is treated as
    clipped rather than complete. It belongs to the request profile: a brand
    ranking that returns 4 characters is broken even though nothing errored.
    """
    feedback = getattr(response, "prompt_feedback", None)
    block_reason = enum_name(getattr(feedback, "block_reason", None))
    if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
        # Input rejected before generation: no candidate exists at all.
        # Distinct from an output-side block because it is a property of the
        # prompt template, so it recurs for every request built from it.
        message = getattr(feedback, "block_reason_message", None)
        return Disposition.PROMPT_BLOCKED, message or block_reason

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return Disposition.VOID, "no candidates returned"

    finish = enum_name(getattr(candidates[0], "finish_reason", None))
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
        floor = max(1, min_expected_chars)
        if len(text) < floor:
            return (
                Disposition.CLIPPED,
                f"finish_reason={finish or 'unset'} with {len(text)} chars, "
                f"below floor of {floor}",
            )
        return Disposition.COMPLETE, None

    return Disposition.VOID, f"unrecognised finish_reason={finish}"


__all__ = [
    "block_reason_of",
    "classify_response",
    "enum_name",
    "finish_reason_of",
    "traffic_type_of",
    "usage_from_response",
    "visible_text",
]
