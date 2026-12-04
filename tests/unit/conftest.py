import pytest

from tests.fakes import FakeFoundry, FakeOpenAI
from underwriting.config import Settings


@pytest.fixture
def fake_foundry() -> FakeFoundry:
    return FakeFoundry()


@pytest.fixture
def fake_openai() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def settings() -> Settings:
    """Settings for the Foundry primary and the OpenAI fallback, with test keys."""
    return Settings(
        foundry_api_key="test-key", foundry_resource="test-resource", openai_api_key="test-openai"
    )
