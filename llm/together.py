import os
from typing import Any, cast

from together import AsyncTogether

try:
    from together.types.chat.completion_create_params import (
        MessageChatCompletionUserMessageParam,
        MessageChatCompletionSystemMessageParam,
    )
except ImportError:
    MessageChatCompletionUserMessageParam = Any
    MessageChatCompletionSystemMessageParam = Any

from llm import LLM


class Together(LLM):
    def __init__(self):
        self.__client = AsyncTogether(api_key=os.getenv("TOGETHER_API_KEY", ""))
        self.__model = os.getenv("TOGETHER_MODEL", "")

    def parallelism(self):
        return 100

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        messages = cast(
            Any,
            [
                {"role": "user", "content": question},
                {"role": "system", "content": system_prompt},
            ],
        )

        response = await self.__client.chat.completions.create(
            model=self.__model,
            messages=messages,
            logprobs=1,
            temperature=temperature,
        )

        choice = getattr(response.choices[0], "message", None)
        usage = getattr(response, "usage", None)

        return LLM.SimpleResponse(
            answer=getattr(choice, "content", None) or "",
            input_tokens=getattr(usage, "prompt_tokens", None) or 0,
            output_tokens=getattr(usage, "completion_tokens", None) or 0,
        )