import pytest

from underwriting.policy import load_policy
from underwriting.resilience import ConfigurationError


def test_load_policy_default_path_reads_policy_v1():
    assert load_policy().policy_version == "v1"


def test_load_policy_missing_file_raises_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError):
        load_policy(tmp_path / "missing.json")


def test_load_policy_invalid_json_raises_configuration_error(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text("{not json")

    with pytest.raises(ConfigurationError):
        load_policy(path)


def test_load_policy_missing_section_raises_configuration_error(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"policy_id": "restaurant-bop", "policy_version": "v1"}')

    with pytest.raises(ConfigurationError):
        load_policy(path)
