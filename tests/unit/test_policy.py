import json
from pathlib import Path

import pytest

from underwriting.errors import ConfigurationError
from underwriting.policy import DEFAULT_POLICY_PATH, load_policy

RAW_POLICY = json.loads(DEFAULT_POLICY_PATH.read_text())
REQUIRED_FIELDS = RAW_POLICY["required_inputs"]["application_required_fields"]
RULE_INDEX = {rule["id"]: index for index, rule in enumerate(RAW_POLICY["rules"])}


def _requests_without(code: str) -> dict:
    return {key: text for key, text in RAW_POLICY["information_requests"].items() if key != code}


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


# The content hash: which policy a run started under (resume compares it)


def test_policy_content_hash_ignores_formatting_and_key_order(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(dict(reversed(RAW_POLICY.items())), indent=4))

    assert load_policy(path).content_hash == load_policy().content_hash


@pytest.mark.parametrize(
    "keys, value",
    [
        (("rules", RULE_INDEX["PRIOR_LOSSES"], "description"), "Edited description."),
        (("guardrail", "forced_referral"), "Edited guardrail."),
        (("disclaimer",), "Edited disclaimer."),
    ],
    ids=["rule_description", "guardrail_section", "disclaimer"],
)
def test_policy_content_hash_changes_with_a_section_the_model_does_not_load(tmp_path, keys, value):
    # The file is the policy: an edit anywhere in it is a different policy.
    path = _policy_file(tmp_path, keys, value)

    assert load_policy(path).content_hash != load_policy().content_hash


def test_policy_content_hash_changes_with_a_rule_weight(tmp_path):
    path = _policy_file(tmp_path, ("rules", RULE_INDEX["SOLID_FUEL_COOKING"], "points"), 15)

    assert load_policy(path).content_hash != load_policy().content_hash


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
        (("rules",), RAW_POLICY["rules"][:-1]),
        (("rules",), [*RAW_POLICY["rules"], {"id": "LATE_HOURS", "description": "x"}]),
        (("knockouts",), [*RAW_POLICY["knockouts"], {"id": "KO_HOURS", "description": "x"}]),
        (
            ("rules", RULE_INDEX["HOOD_MAINTENANCE"], "required_interval_months"),
            {"solid_fuel_cookng": 1, "high_volume_cooking": 3, "default": 6},
        ),
        (("rules", RULE_INDEX["PRIOR_LOSSES"], "points_each"), {"cooking_fire": 20}),
        (
            ("rules", RULE_INDEX["PRIOR_LOSSES"], "points_each"),
            {"cooking_fire": 10, "other_claim": 20},
        ),
        (
            ("rules", RULE_INDEX["PRIOR_LOSSES"], "points_each"),
            {"cooking_fire": 20, "other_claim": -10},
        ),
        (
            ("decision_bands",),
            [
                {"decision": "approve", "min_inclusive": 0, "max_inclusive": 30},
                {"decision": "approve", "min_inclusive": 31, "max_inclusive": 60},
                {"decision": "deny", "min_inclusive": 61, "max_inclusive": 100},
            ],
        ),
        (("rules", RULE_INDEX["SOLID_FUEL_COOKING"], "points"), -5),
        (("rules", RULE_INDEX["LIQUOR_SHARE"], "tiers", 0, "points"), -5),
        (("information_requests",), _requests_without("NEW_VENTURE")),
        (("information_requests",), _requests_without("RT_APPLICATION_INCONSISTENCY")),
        (("information_requests",), _requests_without("UNC_PROTECTION_CLASS")),
        (
            ("decision_bands",),
            [
                {"decision": "deny", "min_inclusive": 0, "max_inclusive": 30},
                {"decision": "refer", "min_inclusive": 31, "max_inclusive": 60},
                {"decision": "approve", "min_inclusive": 61, "max_inclusive": 100},
            ],
        ),
        (
            ("uncertainty_reasons", "PROPERTY_PROTECTION"),
            {"sprinklered": "UNC_SPRINKLER_STATUS"},
        ),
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
        (("escalation_reasons", 0, "id"), "ESC_RENAMED"),
        (("escalation_reasons",), RAW_POLICY["escalation_reasons"][:-1]),
        (("decision_precedence",), list(reversed(RAW_POLICY["decision_precedence"]))),
        (("decision_precedence", 3), "Otherwise: approve."),
    ],
    ids=[
        "required_fields_differ_from_application_form",
        "unsupported_required_source",
        "required_source_left_out",
        "zero_year_lookback",
        "rule_left_out",
        "rule_without_code",
        "knockout_without_code",
        "hood_interval_key_misspelled",
        "loss_points_key_missing",
        "other_claim_weighs_more_than_cooking_fire",
        "negative_loss_points",
        "middle_band_labelled_approve",
        "negative_rule_points",
        "negative_tier_points",
        "rule_without_information_request",
        "trigger_without_information_request",
        "uncertainty_reason_without_information_request",
        "bands_in_reverse_order",
        "uncertainty_reason_missing",
        "allowed_field_not_on_application_form",
        "allowed_field_not_a_yes_no_answer",
        "field_comparison_on_category_without_field",
        "intake_precondition_without_code",
        "enrichment_precondition_without_code",
        "escalation_code_renamed",
        "escalation_code_left_out",
        "decision_precedence_reordered",
        "decision_precedence_step_edited",
    ],
)
def test_load_policy_unsupported_content_raises_configuration_error(tmp_path, keys, value):
    path = _policy_file(tmp_path, keys, value)

    with pytest.raises(ConfigurationError):
        load_policy(path)
