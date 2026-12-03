import pytest

from underwriting.config import Settings
from underwriting.resilience import ConfigurationError

CREDENTIALS = {"ANTHROPIC_FOUNDRY_API_KEY": "key", "ANTHROPIC_FOUNDRY_RESOURCE": "resource"}


@pytest.fixture
def default_settings() -> Settings:
    return Settings.from_env(CREDENTIALS)


def test_settings_only_credentials_set_model_is_opus_5(default_settings):
    assert default_settings.model == "claude-opus-5"


def test_settings_only_credentials_set_fallback_is_sonnet_5(default_settings):
    assert default_settings.fallback_model == "claude-sonnet-5"


def test_settings_only_credentials_set_effort_is_medium(default_settings):
    assert default_settings.effort == "medium"


def test_settings_default_timeouts_fit_primary_and_fallback_requests_in_node(default_settings):
    assert 2 * default_settings.request_timeout_s < default_settings.node_timeout_s


def test_settings_key_and_resource_set_credentials_check_passes(default_settings):
    default_settings.require_foundry_credentials()  # raises ConfigurationError if not


def test_settings_fallback_requests_outlast_node_timeout_raises_configuration_error():
    # 45 s primary timeout + 45 s fallback request would outlast an 80 s node.
    env = {"UNDERWRITING_REQUEST_TIMEOUT_S": "45", "UNDERWRITING_NODE_TIMEOUT_S": "80"}

    with pytest.raises(ConfigurationError):
        Settings.from_env(env)


def test_settings_no_fallback_one_request_inside_node_timeout_is_accepted():
    settings = Settings(fallback_model=None, request_timeout_s=45, node_timeout_s=80)

    assert settings.fallback_model is None


def test_settings_no_fallback_request_equal_to_node_timeout_raises_value_error():
    with pytest.raises(ValueError):
        Settings(fallback_model=None, request_timeout_s=60, node_timeout_s=60)


def test_settings_fallback_same_as_primary_raises_configuration_error():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"UNDERWRITING_FALLBACK_MODEL": "claude-opus-5"})


def test_settings_unknown_effort_raises_configuration_error():
    with pytest.raises(ConfigurationError):
        Settings.from_env({"UNDERWRITING_EFFORT": "extreme"})


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"ANTHROPIC_FOUNDRY_API_KEY": "key"},
        {
            **CREDENTIALS,
            "ANTHROPIC_FOUNDRY_BASE_URL": "https://resource.services.ai.azure.com/anthropic/",
        },
    ],
    ids=["nothing_set", "key_without_endpoint", "resource_and_base_url_both_set"],
)
def test_settings_credentials_missing_or_ambiguous_raise_configuration_error(env):
    settings = Settings.from_env(env)

    with pytest.raises(ConfigurationError):
        settings.require_foundry_credentials()
