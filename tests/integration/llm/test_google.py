import pytest

from tests.markers import requires_google_credentials

pytestmark = [pytest.mark.integration, requires_google_credentials]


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
