import os

from together import AsyncTogether
from together.error import (
    APIError as TogetherAPIError,
    AuthenticationError,
    RateLimitError,
)
from together.types.chat.completion_create_params import (
    MessageChatCompletionUserMessageParam,
    MessageChatCompletionSystemMessageParam,
)

from llm import LLM
from llm.errors import (
    LLMAuthenticationError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServerError,
)
from llm.retry import with_retries

PROVIDER = "together"


def _translate_error(e: TogetherAPIError) -> Exception:
    msg = str(e)

    if isinstance(e, RateLimitError):
        return LLMRateLimitError(msg, PROVIDER)
    if isinstance(e, AuthenticationError):
        return LLMAuthenticationError(msg, PROVIDER)

    status = getattr(e, "status_code", 0)
    if status >= 500:
        return LLMServerError(msg, PROVIDER)

    return LLMInvalidRequestError(msg, PROVIDER)


class Together(LLM):
    def __init__(self, max_retries: int = 3):
        self.__client = AsyncTogether(api_key=os.getenv("TOGETHER_API_KEY"))
        self.__model = os.getenv("TOGETHER_MODEL")
        self.__max_retries = max_retries

    def parallelism(self):
        return 100

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        async def _call():
            try:
                return await self.__client.chat.completions.create(
                    model=self.__model,
                    messages=[
                        MessageChatCompletionUserMessageParam(role="user", content=question),
                        MessageChatCompletionSystemMessageParam(role="system", content=system_prompt),
                    ],
                    logprobs=1,
                    temperature=temperature,
                )
            except TogetherAPIError as e:
                raise _translate_error(e) from e

        response = await with_retries(_call, max_retries=self.__max_retries)

        return LLM.SimpleResponse(
            answer=response.choices[0].message.content,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )