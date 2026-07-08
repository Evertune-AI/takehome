import config
import pytest

requires_google_credentials = pytest.mark.skipif(
    not config.has_google_credentials(),
    reason="Set GOOGLE_CLOUD_PROJECT (and ADC) to run live Gemini integration tests",
)
