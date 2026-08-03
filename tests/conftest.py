"""Shared fixtures.

Responses are built from the real SDK types rather than hand-rolled stubs. It
costs nothing and means the tests exercise the field names, enum types and
optionality the vendor actually returns -- a hand-rolled mock agrees with
whatever the code under test expects, including when both are wrong.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

import pytest
from google.genai import types


def make_response(
    *,
    text: str | None = "1. Brand A — a plausible looking ranking answer.",
    thought_text: str | None = None,
    finish_reason: Any = types.FinishReason.STOP,
    block_reason: Any = None,
    prompt_tokens: int = 41,
    visible_tokens: int = 612,
    thought_tokens: int = 380,
    cached_tokens: int = 0,
    traffic_type: Any = types.TrafficType.ON_DEMAND,
    model_version: str | None = "gemini-2.5-flash-002",
    candidates: bool = True,
) -> types.GenerateContentResponse:
    """Build a response with the shape a real call would return."""
    parts: list[types.Part] = []
    if thought_text is not None:
        parts.append(types.Part(text=thought_text, thought=True))
    if text is not None:
        parts.append(types.Part(text=text))

    candidate_list = None
    if candidates:
        candidate_list = [
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=finish_reason,
            )
        ]

    feedback = None
    if block_reason is not None:
        feedback = types.GenerateContentResponsePromptFeedback(
            block_reason=block_reason
        )

    return types.GenerateContentResponse(
        candidates=candidate_list,
        prompt_feedback=feedback,
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=visible_tokens,
            thoughts_token_count=thought_tokens,
            cached_content_token_count=cached_tokens,
            traffic_type=traffic_type,
        ),
        model_version=model_version,
    )


class FakeClient:
    """Minimal stand-in for ``genai.Client`` exposing only what we call."""

    def __init__(self, handler: Callable[..., Any]) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=handler),
            close=self._close,
        )
        self.calls: list[dict[str, Any]] = []

    async def _close(self) -> None:
        return None


@pytest.fixture
def response_factory():
    return make_response
