
import os

from google import genai
from google.genai import types

from llm import LLM

class Gemini(LLM):
    def __init__(self):
        self.__client = genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        )
        self.__model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def parallelism(self):
        return 100

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        response = await self.__client.aio.models.generate_content(
            model=self.__model,
            contents=question,
            config=types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_prompt,
            )
        )

        return LLM.SimpleResponse(
            answer=response.text,
            input_tokens=response.usage_metadata.prompt_token_count,
            # gemini-2.5-flash is a hybrid reasoning model: thinking tokens are billed
            # as output but aren't included in candidates_token_count.
            output_tokens=response.usage_metadata.candidates_token_count + (response.usage_metadata.thoughts_token_count or 0),
        )
