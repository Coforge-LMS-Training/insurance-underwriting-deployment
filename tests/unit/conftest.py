import pytest

from tests.fakes import FakeFoundry
from underwriting.config import Settings


@pytest.fixture
def fake_foundry() -> FakeFoundry:
    return FakeFoundry()


@pytest.fixture
def settings() -> Settings:
    """Settings for one deployment; fallback tests set `fallback_model` themselves."""
    return Settings(
        foundry_api_key="test-key", foundry_resource="test-resource", fallback_model=None
    )
