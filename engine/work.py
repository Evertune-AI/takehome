"""The unit of work.

Deliberately carries its own identity and its own profile. ``item_id`` is what
makes resume idempotent -- a rerun skips items already recorded rather than
reissuing them -- and ``profile`` is what lets one queue serve several request
shapes while still reporting per profile -- needed from day one even though
the queue split itself is deferred.

The GEO fields are optional and pass through to the record untouched. They are
not interpreted here: the pipeline's job is to issue the request and store the
answer, and every question about what the answer *means* belongs to the
analysis stage reading the JSONL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class WorkItem:
    """One request to issue."""

    item_id: str
    question: str
    profile: str = "default"
    system_prompt: str | None = None

    #: Which prompt template produced ``question``. Recorded so a systematic
    #: refusal or clipping rate can be traced back to the template rather than
    #: appearing as scattered per-request noise.
    template_id: str | None = None

    #: Domain context, passed through to the record for analysis to group on.
    category: str | None = None
    audience: str | None = None
    brands_asked: list[str] = field(default_factory=list)

    #: Anything else worth keeping alongside the answer.
    extra: dict[str, Any] = field(default_factory=dict)

    def context(self) -> dict[str, Any]:
        """The fields that belong in the record, minus the prompt text itself."""
        return {
            "item_id": self.item_id,
            "profile": self.profile,
            "template_id": self.template_id,
            "category": self.category,
            "audience": self.audience,
            "brands_asked": list(self.brands_asked),
            **self.extra,
        }


__all__ = ["WorkItem"]
