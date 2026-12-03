import json
from pathlib import Path

import pytest

from underwriting.policy import DEFAULT_POLICY_PATH, load_policy
from underwriting.resilience import ConfigurationError

REQUIRED_FIELDS = json.loads(DEFAULT_POLICY_PATH.read_text())["required_inputs"][
    "application_required_fields"
]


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


def _policy_file(tmp_path: Path, keys: tuple, value: object) -> Path:
    """A copy of policy_v1.json with the value at `keys` replaced."""
    raw = json.loads(DEFAULT_POLICY_PATH.read_text())
    parent = raw
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = value
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(raw))
    return path


@pytest.mark.parametrize(
    "keys, value",
    [
        (("required_inputs", "application_required_fields"), REQUIRED_FIELDS[:-1]),
        (
            ("required_inputs", "required_sources"),
            ["property_records", "claims_history", "credit_report"],
        ),
        (("required_inputs", "required_sources"), ["property_records"]),
        (("loss_lookback_years",), 0),
        (
            ("finding_categories", "intake", "categories", 0, "allowed_fields"),
            ["solid_fuel_cookin", "high_volume_cooking"],
        ),
        (
            ("finding_categories", "intake", "categories", 0, "allowed_fields"),
            ["alcohol_sales_pct"],
        ),
        (
            ("finding_categories", "intake", "categories", 1, "precondition"),
            "application[field] != implied_value",
        ),
        (
            ("finding_categories", "intake", "categories", 0, "precondition"),
            "application.locations == 1",
        ),
        (
            ("finding_categories", "enrichment", "categories", 0, "precondition"),
            "application.locations == 1",
        ),
    ],
    ids=[
        "required_fields_differ_from_application_form",
        "unsupported_required_source",
        "required_source_left_out",
        "zero_year_lookback",
        "allowed_field_not_on_application_form",
        "allowed_field_not_a_yes_no_answer",
        "field_comparison_on_category_without_field",
        "intake_precondition_without_code",
        "enrichment_precondition_without_code",
    ],
)
def test_load_policy_unsupported_content_raises_configuration_error(tmp_path, keys, value):
    path = _policy_file(tmp_path, keys, value)

    with pytest.raises(ConfigurationError):
        load_policy(path)
