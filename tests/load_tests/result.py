from dataclasses import dataclass


@dataclass
class Result:
    """One completed LLM call"""

    success: bool
    question: str
    timestamp: float
    response_time_s: float
    answer: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    tool_tokens: int = 0
    error_type: str | None = None
    error_str: str | None = None
