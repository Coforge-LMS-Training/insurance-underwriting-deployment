import pytest

from tests.fakes import FakeBedrock, FakeFoundry, FakeOpenAI
from underwriting.config import Settings


@pytest.fixture
def fake_foundry() -> FakeFoundry:
    return FakeFoundry()


@pytest.fixture
def fake_bedrock() -> FakeBedrock:
    return FakeBedrock()


@pytest.fixture
def fake_openai() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def settings() -> Settings:
    """Settings for the Foundry primary and the Bedrock fallback, with test keys (the OpenAI
    one is for tests that select that fallback)."""
    return Settings(
        foundry_api_key="test-key", foundry_resource="test-resource", openai_api_key="test-openai"
    )
