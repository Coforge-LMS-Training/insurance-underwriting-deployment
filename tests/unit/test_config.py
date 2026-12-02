import pytest

from underwriting.config import Settings
from underwriting.resilience import ConfigurationError


def test_defaults_when_only_credentials_are_set():
    settings = Settings.from_env(
        {"ANTHROPIC_FOUNDRY_API_KEY": "key", "ANTHROPIC_FOUNDRY_RESOURCE": "resource"}
    )

    assert settings.model == "claude-opus-5-5"
    assert settings.fallback_model == "claude-sonnet-5-5"
    assert settings.effort == "medium"
    assert 2 * settings.request_timeout_s < settings.node_timeout_s
    settings.require_foundry_credentials()


def test_primary_and_fallback_requests_must_fit_inside_the_node_timeout():
    # 45 s primary timeout + 45 s fallback request would outlast an 80 s node.
    with pytest.raises(ConfigurationError):
        Settings.from_env(
            {"UNDERWRITING_REQUEST_TIMEOUT_S": "45", "UNDERWRITING_NODE_TIMEOUT_S": "80"}
        )


def test_without_fallback_one_request_must_fit_inside_the_node_timeout():
    settings = Settings(fallback_model=None, request_timeout_s=45, node_timeout_s=80)
    assert settings.fallback_model is None
    with pytest.raises(ValueError):
        Settings(fallback_model=None, request_timeout_s=60, node_timeout_s=60)


def test_fallback_must_be_a_different_deployment():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"UNDERWRITING_FALLBACK_MODEL": "claude-opus-5-5"})


def test_invalid_effort_is_a_configuration_error():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"UNDERWRITING_EFFORT": "extreme"})


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"ANTHROPIC_FOUNDRY_API_KEY": "key"},
        {
            "ANTHROPIC_FOUNDRY_API_KEY": "key",
            "ANTHROPIC_FOUNDRY_RESOURCE": "resource",
            "ANTHROPIC_FOUNDRY_BASE_URL": "https://resource.services.ai.azure.com/anthropic/",
        },
    ],
)
def test_missing_or_ambiguous_credentials_fail_fast(env):
    with pytest.raises(ConfigurationError):
        Settings.from_env(env).require_foundry_credentials()
