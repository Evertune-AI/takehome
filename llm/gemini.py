
import asyncio
import random
from llm import LLM
from google import genai
from google.genai import types
from google.genai import errors

'''
# 408 request timeout at gateway/proxy level
# 429 too many requests - rate limit reached
# 500 internal server error - transient error under load
# 502 bad gateway, transient upstream/proxy failure
# 503 service unavailable - model overloaded
# 504 gateway timeout, transient - seen during load testing at concurrency=30
'''
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

class Gemini(LLM):
    def __init__(self):
        project =  "evertune-tests"
        location = "us-central1"
        self._model = "gemini-2.5-flash"
        self._client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )
        self._timeout_ms = 30000
        self._max_retries = 3

    def parallelism(self):
        return 30

    async def ask_generic_question(self, system_prompt: str, question: str, 
            temperature: float) -> LLM.SimpleResponse:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            http_options=types.HttpOptions(timeout=self._timeout_ms),
        )

        for attempt in range(self._max_retries + 1):
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self._model,
                        contents=question,
                        config=config,
                    ), timeout=self._timeout_ms/1000
                )
                return self._to_simple_response(response, attempt_count=attempt+1)
            
            except (errors.APIError, asyncio.TimeoutError) as e:
                is_timeout = isinstance(e, asyncio.TimeoutError)
                code = None if is_timeout else e.code
                if (
                    not is_timeout and code not in _RETRYABLE_STATUS_CODES
                ) or (attempt==self._max_retries):
                    raise
                backoff = (2**attempt) + random.uniform(0,1) 
                await asyncio.sleep(backoff)
        raise RuntimeError("Unreachable: this line should be impossible to reach.")

    def _to_simple_response(self, response, attempt_count: int = 1) -> LLM.SimpleResponse:
        usage = response.usage_metadata
        answer = None
        try:
            answer = response.text
        except Exception:
            answer = None

        if answer is None:
            finish_reason = None
            if response.candidates:
                finish_reason = response.candidates[0].finish_reason
            answer = f"[no text content, finish_reason={finish_reason}]"
        return LLM.SimpleResponse(
            answer=answer,
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
        )