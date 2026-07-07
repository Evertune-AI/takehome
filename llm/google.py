from config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_MODEL, GOOGLE_GENAI_USE_VERTEXAI
from google import genai
from google.genai.types import GenerateContentConfig, HttpOptions, ThinkingBudgetTokens

from .llm import LLM

_THINKING_BUDGET = 0  # optimized for generic questions.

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
                thinking_budget_tokens=ThinkingBudgetTokens(token_limit=_THINKING_BUDGET),
            ),
        )

        # TODO: Handle errors and exceptions.

        usage = response.usage_metadata

        output_tokens = usage.candidates_token_count if usage else None

        return LLM.SimpleResponse(
            answer=response.text,
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=output_tokens,
        )
