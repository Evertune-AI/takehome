import os
import httpx
from google import genai
from google.genai import types

from llm import LLM

class Gemini(LLM):
    """Gemini Generative AI, via the google-genai SDK.

    Deviates from the Together provider in a few ways:
    - Auth is Google application-default credentials (service account or
      `gcloud auth application-default login`), not an API key, so the client
      is configured with project/location instead of a key.
    - The genai SDK takes the system prompt as per-request config
      (system_instruction) rather than as a chat message.
    - The SDK's default httpx connection pool (max_connections=100) is far too
      small for high-concurrency use, so the async client is constructed with
      a pool sized at 2.5x parallelism(): the advertised concurrency is the
      intended binding constraint, and the pool is a backstop with headroom
      for retry/keep-alive transients. NOTE: with default settings the SDK
      already retries 429s internally (~5 attempts, exponential backoff) —
      retries observed downstream include those.
    - Model, location, parallelism, and request timeout are env-configurable
      with defaults (GEMINI_MODEL, GOOGLE_CLOUD_LOCATION [default "global"],
      GEMINI_PARALLELISM, GEMINI_REQUEST_TIMEOUT_S).
    """
    def __init__(self):
        self.__parallelism = int(os.getenv("GEMINI_PARALLELISM", "100"))
        max_connections = int(self.__parallelism * 2.5)
        timeout_s = float(os.getenv("GEMINI_REQUEST_TIMEOUT_S", "120"))
        self.__client = genai.Client(
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            # Global endpoint default: larger multi-region capacity pool, fewer 429s
            # (validated in load tests; see WRITEUP.md). Pin GOOGLE_CLOUD_LOCATION
            # (e.g. us-central1) if regional processing is required.
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
            http_options=types.HttpOptions(
                httpx_async_client=httpx.AsyncClient(
                    limits=httpx.Limits(
                        max_connections=max_connections,
                        max_keepalive_connections=max_connections,
                    ),
                    timeout=httpx.Timeout(timeout_s),
                ),
            ),
        )
        self.__model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def parallelism(self):
        return self.__parallelism

    async def ask_generic_question(self, system_prompt: str, question: str, temperature: float) -> LLM.SimpleResponse:
        response = await self.__client.aio.models.generate_content(
            model=self.__model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                candidate_count=1,
                response_logprobs=True,
                logprobs=1
            ),
        )

        input_tokens = -1
        output_tokens = -1

        if response.text is None:
            raise ValueError("No text generated")

        if response.usage_metadata is not None:
            if response.usage_metadata.prompt_token_count is not None:
                input_tokens = response.usage_metadata.prompt_token_count

            if response.usage_metadata.total_token_count is not None and input_tokens != -1:
                # decided to calculate "output tokens" as the cost to generate the response (including thinking, tools, etc) separate from the input
                output_tokens = response.usage_metadata.total_token_count - input_tokens

        return LLM.SimpleResponse(
            answer=response.text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
