from config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_MODEL, GOOGLE_GENAI_USE_VERTEXAI
from google import genai
from google.genai.types import (
    Candidate,
    Content,
    FinishReason,
    GenerateContentConfig,
    GenerateContentResponse,
    GenerateContentResponsePromptFeedback,
    HttpOptions,
    Part,
    ThinkingConfig,
)

from .llm import LLM

_THINKING_BUDGET = 0  # optimized for generic questions.

_ACCEPTABLE_FINISH_REASONS = frozenset({
    None,
    FinishReason.STOP,
    FinishReason.MAX_TOKENS,
    FinishReason.FINISH_REASON_UNSPECIFIED,
})


########################################################
# Error handling
########################################################

class GoogleLLMError(Exception):
    """Raised when Gemini returns HTTP 200 without usable content."""


class GooglePromptBlockedError(GoogleLLMError):
    def __init__(
        self,
        block_reason: str,
        *,
        block_reason_message: str | None = None,
        response_id: str | None = None,
    ):
        self.block_reason = block_reason
        self.block_reason_message = block_reason_message
        self.response_id = response_id
        message = f"Prompt blocked: {block_reason}"
        if block_reason_message:
            message += f" ({block_reason_message})"
        if response_id:
            message += f" [response_id={response_id}]"
        super().__init__(message)


class GoogleEmptyResponseError(GoogleLLMError):
    def __init__(self, reason: str, *, response_id: str | None = None):
        self.reason = reason
        self.response_id = response_id
        message = reason
        if response_id:
            message += f" [response_id={response_id}]"
        super().__init__(message)


class GoogleResponseFilteredError(GoogleLLMError):
    def __init__(
        self,
        finish_reason: str,
        *,
        finish_message: str | None = None,
        response_id: str | None = None,
    ):
        self.finish_reason = finish_reason
        self.finish_message = finish_message
        self.response_id = response_id
        message = f"Response filtered: {finish_reason}"
        if finish_message:
            message += f" ({finish_message})"
        if response_id:
            message += f" [response_id={response_id}]"
        super().__init__(message)

########################################################
# Helper functions
########################################################

def _validate_generate_content_response(response: GenerateContentResponse) -> str:
    response_id = response.response_id

    if response.prompt_feedback and response.prompt_feedback.block_reason:
        feedback = response.prompt_feedback
        raise GooglePromptBlockedError(
            str(feedback.block_reason),
            block_reason_message=feedback.block_reason_message,
            response_id=response_id,
        )

    if not response.candidates:
        raise GoogleEmptyResponseError("No candidates in response", response_id=response_id)

    candidate = response.candidates[0]
    finish_reason = candidate.finish_reason
    if finish_reason not in _ACCEPTABLE_FINISH_REASONS:
        raise GoogleResponseFilteredError(
            str(finish_reason),
            finish_message=candidate.finish_message,
            response_id=response_id,
        )

    text = response.text
    if not text:
        raise GoogleEmptyResponseError("No text in response", response_id=response_id)

    return text

########################################################
# Google class
########################################################

class Google(LLM):
    def __init__(self):
        self.__client = genai.Client(
            vertexai=GOOGLE_GENAI_USE_VERTEXAI,
            http_options=HttpOptions(api_version="v1"),
            project=GOOGLE_CLOUD_PROJECT,
            location=GOOGLE_CLOUD_LOCATION,
        )
        self.__model = GOOGLE_MODEL

    def parallelism(self):
        return 100  # TODO: Find the correct value and properly structure this for rate limiting.

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        response = await self.__client.aio.models.generate_content(
            model=self.__model,
            contents=question,
            config=GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                thinking_config=ThinkingConfig(thinking_budget=_THINKING_BUDGET),
            ),
        )

        answer = _validate_generate_content_response(response)

        usage = response.usage_metadata
        return LLM.SimpleResponse(
            answer=answer,
            input_tokens=usage.prompt_token_count if usage else 0,
            output_tokens=usage.candidates_token_count if usage else 0,
        )
