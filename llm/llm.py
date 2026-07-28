from dataclasses import dataclass

class LLM:
    @dataclass
    class SimpleResponse:
        answer: str
        input_tokens: int
        output_tokens: int

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> SimpleResponse:
        raise NotImplementedError()

    def parallelism(self):
        raise NotImplementedError()

    def model_name(self) -> str:
        raise NotImplementedError()

    async def aclose(self) -> None:
        """No-op by default -- only providers that own their own connection
        pool (e.g. Gemini) need to override this."""