from dataclasses import dataclass


class LLM:
    @dataclass
    class SimpleResponse:
        answer: str
        input_tokens: int
        output_tokens: int
        thinking_tokens: int = 0

    async def ask_generic_question(
        self,
        system_prompt: str,
        question: str,
        temperature: float,
    ) -> SimpleResponse:
        raise NotImplementedError()

    def parallelism(self) -> int:
        raise NotImplementedError()
