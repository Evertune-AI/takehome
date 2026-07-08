import pytest
from google.genai.types import (
    BlockedReason,
    Candidate,
    Content,
    FinishReason,
    GenerateContentResponse,
    GenerateContentResponsePromptFeedback,
    Part,
)

from llm.google import (
    Google,
    GoogleEmptyResponseError,
    GooglePromptBlockedError,
    GoogleResponseFilteredError,
    _validate_generate_content_response,
)

pytestmark = pytest.mark.unit


def _response_with_text(text: str, *, finish_reason: FinishReason | None = FinishReason.STOP):
    return GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text=text)]),
                finish_reason=finish_reason,
            )
        ],
    )


def test_parallelism():
    assert Google().parallelism() == 100


def test_validate_accepts_stop_with_text():
    response = _response_with_text("hello")
    assert _validate_generate_content_response(response) == "hello"


def test_validate_accepts_max_tokens_with_text():
    response = _response_with_text("partial", finish_reason=FinishReason.MAX_TOKENS)
    assert _validate_generate_content_response(response) == "partial"


def test_validate_raises_on_blocked_prompt():
    response = GenerateContentResponse(
        prompt_feedback=GenerateContentResponsePromptFeedback(
            block_reason=BlockedReason.SAFETY,
            block_reason_message="blocked for safety",
        ),
    )
    with pytest.raises(GooglePromptBlockedError, match="SAFETY"):
        _validate_generate_content_response(response)


def test_validate_raises_on_missing_candidates():
    with pytest.raises(GoogleEmptyResponseError, match="No candidates"):
        _validate_generate_content_response(GenerateContentResponse())


def test_validate_raises_on_missing_text():
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[]), finish_reason=FinishReason.STOP)],
    )
    with pytest.raises(GoogleEmptyResponseError, match="No text"):
        _validate_generate_content_response(response)


def test_validate_raises_on_safety_finish_reason():
    response = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(parts=[Part(text="filtered")]),
                finish_reason=FinishReason.SAFETY,
                finish_message="safety filter",
            )
        ],
    )
    with pytest.raises(GoogleResponseFilteredError, match="SAFETY"):
        _validate_generate_content_response(response)
