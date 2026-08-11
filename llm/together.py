import os
from together import AsyncTogether
from together.types.chat.completion_create_params import MessageChatCompletionUserMessageParam, MessageChatCompletionSystemMessageParam

from llm import LLM

class Together(LLM):
    def __init__(self):
        self.__client = AsyncTogether(api_key=os.getenv("TOGETHER_API_KEY"))
        model = os.getenv("TOGETHER_MODEL")
        if not model:
            raise ValueError("TOGETHER_MODEL environment variable must be set")
        self.__model = model

    def parallelism(self):
        return 100

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        response = await self.__client.chat.completions.create(
            model=self.__model,
            messages=[
                MessageChatCompletionUserMessageParam(role="user", content=question),
                MessageChatCompletionSystemMessageParam(role="system", content=system_prompt),
            ],
            logprobs=1,
            temperature=temperature,
        )

        message = response.choices[0].message
        if message is None or message.content is None:
            raise ValueError("No content generated")

        if response.usage is None:
            return LLM.SimpleResponse(
                answer=message.content,
                input_tokens=-1,
                output_tokens=-1,
            )

        return LLM.SimpleResponse(
            answer=message.content,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )