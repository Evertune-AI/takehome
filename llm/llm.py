from dataclasses import dataclass

class LLM:
    @dataclass
    class SimpleResponse:
        answer: str
        input_tokens: int
        output_tokens: int
        thinking_tokens: int = 0
        tool_tokens: int = 0

    @dataclass
    class SimpleRequest:
        system_prompt: str
        question: str
        temperature: float

    async def ask_generic_question(self, simple_request: SimpleRequest) -> SimpleResponse:
        raise NotImplementedError()
