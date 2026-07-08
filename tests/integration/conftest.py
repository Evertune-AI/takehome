import pytest

from llm.google import Google

@pytest.fixture
def google_client():
    return Google()
