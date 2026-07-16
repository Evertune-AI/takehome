import os

import pytest

from llm import Gemini, Together

SYSTEM_PROMPT = "You are a terse assistant. Answer in one short sentence."
QUESTION = "What is the capital of France?"


def _requires_together():
    if not os.getenv("TOGETHER_API_KEY") or not os.getenv("TOGETHER_MODEL"):
        pytest.skip("TOGETHER_API_KEY / TOGETHER_MODEL not set")
    return Together()


@pytest.mark.parametrize(
    "make_provider",
    [
        pytest.param(Gemini, id="gemini"),
        pytest.param(_requires_together, id="together"),
    ],
)
async def test_ask_generic_question_returns_sane_response(make_provider):
    provider = make_provider()

    response = await provider.ask_generic_question(SYSTEM_PROMPT, QUESTION, temperature=0.0)

    assert response.answer.strip()
    assert response.input_tokens > 0
    assert response.output_tokens > 0
