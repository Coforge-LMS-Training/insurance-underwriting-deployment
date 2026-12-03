"""Typed contracts between the stages. Each model is read-only once created."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny

# Free text with at least one non-whitespace character.
Text = Annotated[str, Field(pattern=r"\S")]


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True)


class Application(_Contract):
    """The application form. Every field is required (policy `application_required_fields`).

    Strict types: a string "true" or "1" is invalid, not converted, because a wrong answer
    on the form must reach a human rather than be guessed. Values the program doesn't
    accept (another business class, several locations) are valid here; they are knockouts.
    """

    model_config = ConfigDict(strict=True)

    case_id: Text
    # JSON has no date type, so the ISO date string is converted.
    submitted_on: date = Field(strict=False)
    business_id: Text
    business_name: Text
    business_class: Text
    locations: int = Field(ge=1)
    annual_revenue: int = Field(ge=0)
    years_in_business: int = Field(ge=0)
    alcohol_sales_pct: int = Field(ge=0, le=100)
    property_coverage_requested: int = Field(ge=0)
    liability_coverage_requested: int = Field(ge=0)
    solid_fuel_cooking: bool
    high_volume_cooking: bool
    fire_suppression_present: bool
    hood_cleaning_interval_months: int = Field(ge=1)
    prior_claims_last_3_years: int = Field(ge=0)
    business_description: Text


class ValidationIssue(_Contract):
    """A blocking problem with one application field."""

    field: str
    problem: Literal["missing", "invalid"]
    detail: str


class Finding(_Contract):
    """A finding the LLM reports. Code verifies it before it counts (DOMAIN.md Section 4).

    The fields are plain strings, not enums, so an unknown category or field reaches the
    verification step and is discarded there, instead of failing the whole response.
    """

    category: str
    quote: str
    field: str | None
    implied_value: bool | None


class IntakeReasoning(_Contract):
    """The intake LLM's structured output."""

    business_summary: str
    findings: list[Finding]


class ClaimFinding(Finding):
    """An enrichment finding: it also names the claim whose description it quotes."""

    claim_id: str | None


class EnrichmentReasoning(_Contract):
    """The enrichment LLM's structured output."""

    findings: list[ClaimFinding]


class DiscardedFinding(_Contract):
    # SerializeAsAny keeps a ClaimFinding's claim_id when the record is saved.
    finding: SerializeAsAny[Finding]
    reason: str


class ValidatedApplication(_Contract):
    application: Application
    business_summary: str
    findings: list[Finding]
    discarded_findings: list[DiscardedFinding]
    referral_triggers: list[str]


class IntakeResult(_Contract):
    """Exactly one of: a validated application, or the blocking validation issues."""

    validated_application: ValidatedApplication | None
    validation_issues: list[ValidationIssue]


class PropertyRecord(_Contract):
    """A property record. Only record_id is required: a missing field makes the rule that
    needs it unknown (policy `unknown_handling`), it doesn't escalate the case."""

    record_id: str
    year_built: int | None = None
    construction: str | None = None
    sprinklered: bool | None = None
    protection_class: int | None = Field(default=None, ge=1, le=10)


class Claim(_Contract):
    claim_id: str
    date_of_loss: date
    coverage: str
    # A claim may have no cause code; risk scoring then classifies it from the description.
    cause_code: str | None = None
    amount_paid: int = Field(ge=0)
    description: str


class ClaimsHistory(_Contract):
    record_id: str
    claims: list[Claim]


class EnrichmentData(_Contract):
    """The records found for the business and what enrichment concluded from them.

    A required source with no record is listed in `missing_sources`; the case is then
    escalated (ESC_MISSING_RECORDS), and the lookback, findings and triggers stay empty.
    """

    property_record: PropertyRecord | None
    claims_history: ClaimsHistory | None
    missing_sources: list[str]
    claims_in_lookback: list[Claim]
    undeclared_claims: int
    findings: list[ClaimFinding]
    discarded_findings: list[DiscardedFinding]
    referral_triggers: list[str]
