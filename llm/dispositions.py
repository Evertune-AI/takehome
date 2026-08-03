"""How a request resolved.

Every request resolves to exactly one :class:`Disposition`. This module holds
the vocabulary and the mapping from faults; deciding which one a *particular
vendor's* response means is that vendor's job -- see
``llm/gemini/classify.py``, where the reasoning about finish reasons lives.

The reason this vocabulary is richer than success/failure: for at least one
vendor, HTTP 200 covers content refusal, recitation blocking, and truncation.
Anything keying on HTTP status records all three as successes, and empty or
partial text reaches analysis as valid data. For GEO a truncated ranking is
worse than an outright failure -- it skews mention counts in a direction
nothing downstream can detect.
"""

from __future__ import annotations

from enum import Enum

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
#: than one that never arrived.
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


_FAULT_DISPOSITIONS: list[tuple[type[ProviderFault], Disposition]] = [
    (ThrottleFault, Disposition.THROTTLED),
    (UpstreamFault, Disposition.UPSTREAM_FAULT),
    (TransportFault, Disposition.LINK_FAULT),
    (CredentialFault, Disposition.CREDENTIAL_FAULT),
    (MalformedRequestFault, Disposition.MALFORMED_REQUEST),
    (DeadlineExceededFault, Disposition.DEADLINE_EXCEEDED),
]


def disposition_for_fault(fault: ProviderFault) -> Disposition:
    """Map a raised fault onto its disposition."""
    for cls, disposition in _FAULT_DISPOSITIONS:
        if isinstance(fault, cls):
            return disposition
    return Disposition.VOID


__all__ = ["UNUSABLE", "Disposition", "disposition_for_fault"]
