import config
import pytest

from .google import Google

requires_google_credentials = pytest.mark.skipif(
    not config.has_google_credentials(),
    reason="Set GOOGLE_CLOUD_PROJECT (and ADC) to run live Gemini integration tests",
)


@pytest.fixture
def google_client():
    return Google()


@requires_google_credentials
@pytest.mark.asyncio
async def test_ask_generic_question_returns_simple_response(google_client):
    response = await google_client.ask_generic_question(
        system_prompt="You are a helpful assistant. Reply with only the numeric answer.",
        question="What is 2+2?",
        temperature=0.0,
    )

    assert response.answer
    assert "4" in response.answer
    assert response.input_tokens > 0
    assert response.output_tokens > 0


@requires_google_credentials
@pytest.mark.asyncio
async def test_parallelism(google_client):
    assert google_client.parallelism() == 100
