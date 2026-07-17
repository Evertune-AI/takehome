from dataclasses import dataclass

class LLM:
    @dataclass(frozen=True)
    class GenerationOptions:
        max_output_tokens: int | None = None
        thinking_budget: int | None = None

    @dataclass
    class SimpleResponse:
        answer: str
        input_tokens: int
        output_tokens: int
        candidate_tokens: int | None = None
        thinking_tokens: int | None = None
        finish_reason: str | None = None

    async def ask_generic_question(
        self,
        system_prompt: str,
        question: str,
        temperature: float,
        options: GenerationOptions | None = None,
    ) -> SimpleResponse:
        raise NotImplementedError()

    def parallelism(self):
        raise NotImplementedError()
