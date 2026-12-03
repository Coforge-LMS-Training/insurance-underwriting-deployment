"""Contract edges not covered through the agents: model output and external records."""

import pytest
from pydantic import ValidationError

from underwriting.schemas import Claim, ClaimsHistory, Finding, IntakeReasoning, PropertyRecord

CLAIM = {
    "claim_id": "CLM-1",
    "date_of_loss": "2025-08-14",
    "coverage": "property",
    "cause_code": "FIRE-OTHER",
    "amount_paid": 18400,
    "description": "Duct fire.",
}


def _history(*claim_ids: str) -> dict:
    return {"record_id": "LOSS-1", "claims": [{**CLAIM, "claim_id": i} for i in claim_ids]}


def test_finding_implied_value_as_string_is_rejected():
    with pytest.raises(ValidationError):
        Finding.model_validate(
            {"category": "c", "quote": "q", "field": "solid_fuel_cooking", "implied_value": "yes"}
        )


def test_property_record_protection_class_as_bool_is_rejected():
    with pytest.raises(ValidationError):
        PropertyRecord.model_validate({"record_id": "P", "protection_class": True})


def test_property_record_sprinklered_as_string_is_rejected():
    with pytest.raises(ValidationError):
        PropertyRecord.model_validate({"record_id": "P", "sprinklered": "no"})


@pytest.mark.parametrize(
    "date_of_loss",
    [0, "2025-08-14T10:00:00", "14/08/2025", "2025-02-30"],
    ids=["number", "datetime", "non_iso", "impossible_day"],
)
def test_claim_date_of_loss_not_a_date_only_string_is_rejected(date_of_loss):
    with pytest.raises(ValidationError):
        Claim.model_validate({**CLAIM, "date_of_loss": date_of_loss})


@pytest.mark.parametrize("cause_code", ["", "   "], ids=["empty", "blank"])
def test_claim_blank_cause_code_is_none(cause_code):
    assert Claim.model_validate({**CLAIM, "cause_code": cause_code}).cause_code is None


@pytest.mark.parametrize("field", ["coverage", "cause_code", "amount_paid", "description"], ids=str)
def test_claim_missing_descriptive_field_is_none(field):
    claim = {name: value for name, value in CLAIM.items() if name != field}

    assert getattr(Claim.model_validate(claim), field) is None


@pytest.mark.parametrize("field", ["claim_id", "date_of_loss"], ids=str)
def test_claim_missing_indispensable_field_is_rejected(field):
    with pytest.raises(ValidationError):
        Claim.model_validate({name: value for name, value in CLAIM.items() if name != field})


def test_claim_blank_claim_id_is_rejected():
    with pytest.raises(ValidationError):
        Claim.model_validate({**CLAIM, "claim_id": " "})


def test_claims_history_duplicate_claim_id_is_rejected():
    with pytest.raises(ValidationError):
        ClaimsHistory.model_validate(_history("CLM-1", "CLM-1"))


def test_claims_history_unique_claim_ids_are_accepted():
    assert len(ClaimsHistory.model_validate(_history("CLM-1", "CLM-2")).claims) == 2


@pytest.mark.parametrize("description", ["", "   "], ids=["empty", "blank"])
def test_claim_blank_description_is_none(description):
    assert Claim.model_validate({**CLAIM, "description": description}).description is None


@pytest.mark.parametrize("summary", ["", "   "], ids=["empty", "blank"])
def test_intake_reasoning_blank_business_summary_is_rejected(summary):
    with pytest.raises(ValidationError):
        IntakeReasoning.model_validate({"business_summary": summary, "findings": []})
