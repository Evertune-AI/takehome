"""Fakes for exercising provider mapping without credentials or network."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def part(text: str | None = None, *, thought: bool = False) -> SimpleNamespace:
    return SimpleNamespace(text=text, thought=thought)


def gemini_response(
    *,
    text: str | None = "answer",
    finish_reason: str | None = "STOP",
    prompt_tokens: int = 100,
    candidates_tokens: int = 40,
    thoughts_tokens: int = 0,
    cached_tokens: int = 0,
    total_tokens: int | None = None,
    traffic_type: str | None = "ON_DEMAND",
    model_version: str = "gemini-2.5-flash-001",
    block_reason: str | None = None,
    thought_parts: list[str] | None = None,
) -> SimpleNamespace:
    """A stand-in shaped like `types.GenerateContentResponse`.

    Built from `SimpleNamespace` rather than the real pydantic models so the
    tests pin *our* mapping rules, and a field the SDK renames shows up as a
    live-smoke failure rather than a silently-passing unit test.
    """
    parts: list[Any] = []
    for thought_text in thought_parts or []:
        parts.append(part(thought_text, thought=True))
    if text is not None:
        parts.append(part(text))

    candidates = []
    if finish_reason is not None or parts:
        candidates.append(
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                finish_reason=finish_reason,
            )
        )

    if total_tokens is None:
        total_tokens = prompt_tokens + candidates_tokens + thoughts_tokens

    return SimpleNamespace(
        candidates=candidates,
        model_version=model_version,
        prompt_feedback=SimpleNamespace(block_reason=block_reason),
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidates_tokens,
            thoughts_token_count=thoughts_tokens,
            cached_content_token_count=cached_tokens,
            total_token_count=total_tokens,
            traffic_type=traffic_type,
        ),
    )


class FakeGenaiClient:
    """Minimal stand-in for `genai.Client`, driven by a scripted response list.

    Each entry is either a response object or an exception instance to raise.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0) if self._responses else gemini_response()
        if isinstance(item, BaseException):
            raise item
        return item
