from typing import Any


def _display_value(value: Any) -> str:
    return str(getattr(value, "value", value))


class GeminiUsageMetadataError(ValueError):
    """Raised when Gemini returns text without the required token usage data."""

    def __init__(self, response: Any):
        self.response = response
        super().__init__("Gemini returned no usage metadata")


class GeminiResponseError(ValueError):
    """Raised when Gemini returns a response that cannot be used as an answer."""

    def __init__(self, response: Any):
        self.response = response

        candidates = getattr(response, "candidates", None) or ()
        self.candidate_finish_reasons = tuple(
            getattr(candidate, "finish_reason", None) for candidate in candidates
        )
        self.candidate_finish_messages = tuple(
            getattr(candidate, "finish_message", None) for candidate in candidates
        )

        prompt_feedback = getattr(response, "prompt_feedback", None)
        self.prompt_block_reason = getattr(prompt_feedback, "block_reason", None)
        self.prompt_block_message = getattr(
            prompt_feedback,
            "block_reason_message",
            None,
        )

        details = []
        for index, (reason, message) in enumerate(
            zip(self.candidate_finish_reasons, self.candidate_finish_messages)
        ):
            candidate_details = []
            if reason is not None:
                candidate_details.append(f"finish_reason={_display_value(reason)}")
            if message:
                candidate_details.append(f"finish_message={message}")
            if candidate_details:
                details.append(f"candidate[{index}] " + ", ".join(candidate_details))

        prompt_details = []
        if self.prompt_block_reason is not None:
            prompt_details.append(
                f"block_reason={_display_value(self.prompt_block_reason)}"
            )
        if self.prompt_block_message:
            prompt_details.append(f"block_message={self.prompt_block_message}")
        if prompt_details:
            details.append("prompt " + ", ".join(prompt_details))

        message = "Gemini returned no usable response"
        if details:
            message += ": " + "; ".join(details)
        super().__init__(message)
