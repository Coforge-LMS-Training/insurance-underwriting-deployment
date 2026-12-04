import pytest

from underwriting.config import Settings
from underwriting.errors import ConfigurationError

CREDENTIALS = {"ANTHROPIC_FOUNDRY_API_KEY": "key", "ANTHROPIC_FOUNDRY_RESOURCE": "resource"}
SENTINEL_KEY = "sk-SENTINEL-0123456789"
SENTINEL_CREDENTIALS = CREDENTIALS | {"ANTHROPIC_FOUNDRY_API_KEY": SENTINEL_KEY}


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


def test_settings_without_fault_mode_injects_no_fault(default_settings):
    assert default_settings.fault_mode is None


def test_settings_fault_mode_is_read_from_the_environment():
    settings = Settings.from_env(CREDENTIALS | {"UNDERWRITING_FAULT_MODE": "persistent"})

    assert settings.fault_mode == "persistent"


def test_settings_transient_fault_fails_twice_by_default(default_settings):
    # Two failed attempts out of three, so the third succeeds.
    assert default_settings.fault_failures == 2


def test_settings_unknown_fault_mode_raises_configuration_error():
    with pytest.raises(ConfigurationError):
        Settings.from_env(CREDENTIALS | {"UNDERWRITING_FAULT_MODE": "sometimes"})


def test_settings_zero_fault_failures_raises_configuration_error():
    with pytest.raises(ConfigurationError):
        Settings.from_env(CREDENTIALS | {"UNDERWRITING_FAULT_FAILURES": "0"})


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


# The API key must never appear in errors or representations, which may reach logs and
# traces; it is unwrapped only where the SDK client is built.


def test_settings_invalid_configuration_error_hides_api_key():
    env = SENTINEL_CREDENTIALS | {"UNDERWRITING_REQUEST_TIMEOUT_S": "90"}

    with pytest.raises(ConfigurationError) as caught:
        Settings.from_env(env)

    assert SENTINEL_KEY[:4] not in str(caught.value)


def test_settings_repr_hides_api_key():
    assert SENTINEL_KEY not in repr(Settings.from_env(SENTINEL_CREDENTIALS))


def test_settings_require_api_key_returns_the_key():
    assert Settings.from_env(SENTINEL_CREDENTIALS).require_api_key() == SENTINEL_KEY
