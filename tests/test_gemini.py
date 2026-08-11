import os
import pytest

from llm import Gemini

pytestmark = pytest.mark.skipif(
    not os.getenv("GOOGLE_CLOUD_PROJECT"),
    reason="requires GOOGLE_CLOUD_PROJECT and application-default credentials",
)

@pytest.mark.asyncio
async def test_ask_generic_question():
    llm = Gemini()
    response = await llm.ask_generic_question(
        system_prompt="You are a concise assistant. Answer with as few words as possible.",
        question="What is 2+2? Answer with just the number.",
        temperature=0.0,
    )

    assert "4" in response.answer
    assert response.input_tokens > 0
    assert response.output_tokens > 0
