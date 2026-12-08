"""Typed contracts between the stages. Each model is read-only once created."""

import re
from datetime import date
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

# Free text with at least one non-whitespace character.
Text = Annotated[str, Field(pattern=r"\S")]


def _date_only(value: Any) -> Any:
    """Accept a date, or a YYYY-MM-DD string; reject numbers, timestamps and other formats."""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value)
    return value


def _blank_to_none(value: Any) -> Any:
    return None if isinstance(value, str) and not value.strip() else value


def _stripped_or_none(value: Any) -> Any:
    """A code compared by exact match: " FIRE-COOKING " must still match FIRE-COOKING."""
    return (value.strip() or None) if isinstance(value, str) else value


# JSON has no date type, so dates arrive as YYYY-MM-DD strings and are converted here;
# the strict date type then rejects anything else.
DateOnly = Annotated[date, BeforeValidator(_date_only)]

type Decision = Literal["approve", "refer", "deny"]


class _Contract(BaseModel):
    # Strict: a wrong type (the string "yes", the number 0 as a date, true as a number) is
    # rejected, not converted, so bad data reaches a human instead of being guessed.
    model_config = ConfigDict(frozen=True, strict=True)


class Application(_Contract):
    """The application form. Every field is required (policy `application_required_fields`).

    Values the program doesn't accept (another business class, several locations) are valid
    here; they are knockouts, decided later.
    """

    case_id: Text
    submitted_on: DateOnly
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

    business_summary: Text
    findings: list[Finding]


class ClaimFinding(Finding):
    """An enrichment finding: it also names the claim whose description it quotes."""

    claim_id: str | None


class EnrichmentReasoning(_Contract):
    """The enrichment LLM's structured output."""

    findings: list[ClaimFinding]


class DiscardedFinding(_Contract):
    """An intake finding that failed verification, and why."""

    finding: Finding
    reason: str


class DiscardedClaimFinding(_Contract):
    """An enrichment finding that failed verification, and why.

    Its own type, not a DiscardedFinding: a checkpoint is rebuilt from the declared field
    types, so a ClaimFinding held as a Finding would come back without its claim_id.
    """

    finding: ClaimFinding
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

    record_id: Text
    year_built: int | None = None
    construction: str | None = None
    sprinklered: bool | None = None
    protection_class: int | None = Field(default=None, ge=1, le=10)


class Claim(_Contract):
    """A claim. claim_id and date_of_loss are indispensable: without them a claim can't be
    cited or placed in the lookback. Any other field may be missing (None)."""

    claim_id: Text
    date_of_loss: DateOnly
    coverage: str | None = None
    # No cause code (or a blank one): risk scoring classifies the claim from its description.
    cause_code: Annotated[str | None, BeforeValidator(_stripped_or_none)] = None
    amount_paid: int | None = Field(default=None, ge=0)
    # A blank description has nothing to quote, so it is treated as missing.
    description: Annotated[str | None, BeforeValidator(_blank_to_none)] = None


class ClaimsHistory(_Contract):
    record_id: Text
    claims: list[Claim]

    @model_validator(mode="after")
    def _claim_ids_are_unique(self) -> Self:
        # A repeated claim_id would count one loss twice and make citations ambiguous.
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("claim_id values must be unique within a claims history")
        return self


class EnrichmentData(_Contract):
    """The records found for the business and what enrichment concluded from them.

    A required source with no record is listed in `missing_sources`; the case is then
    escalated (ESC_MISSING_RECORDS). The claim checks didn't run, so `claims_in_lookback`
    and `undeclared_claims` are None (not measured), and findings and triggers are empty.
    """

    property_record: PropertyRecord | None
    claims_history: ClaimsHistory | None
    missing_sources: list[str]
    claims_in_lookback: list[Claim] | None
    undeclared_claims: int | None
    findings: list[ClaimFinding]
    discarded_findings: list[DiscardedClaimFinding]
    referral_triggers: list[str]

    @property
    def records_complete(self) -> bool:
        """Both records found and the lookback measured: what scoring and recommending need."""
        return (
            not self.missing_sources
            and self.property_record is not None
            and self.claims_history is not None
            and self.claims_in_lookback is not None
        )


class ClaimClassification(_Contract):
    """The scoring LLM's answer for one claim: was it a cooking fire? None means it can't tell."""

    claim_id: str
    cooking_fire: bool | None
    quote: str | None


class ScoringReasoning(_Contract):
    """The risk-scoring LLM's structured output."""

    classifications: list[ClaimClassification]
    explanation: Text


class DiscardedClassification(_Contract):
    classification: ClaimClassification
    reason: str


class RuleResult(_Contract):
    """Points for one policy rule. They differ only when an input to the rule is unknown."""

    rule_id: str
    points_min: int
    points_max: int

    @model_validator(mode="after")
    def _range_is_possible(self) -> Self:
        if not 0 <= self.points_min <= self.points_max:
            raise ValueError("points must satisfy 0 <= points_min <= points_max")
        return self


class UnknownInput(_Contract):
    """An input code couldn't establish, with the uncertainty reason a referral would cite."""

    rule_id: str
    reason_code: str
    # The property record_id or the claim_id the unknown belongs to.
    source_id: str


class RiskAssessment(_Contract):
    """Every knockout and rule, evaluated by code.

    The explanation is advisory. It is the model's, unless code discarded one of the model's
    classifications: the model wrote it before verification, so code writes it instead.
    """

    knockouts: list[str]
    rule_results: list[RuleResult]
    classifications: list[ClaimClassification]
    discarded_classifications: list[DiscardedClassification]
    unknowns: list[UnknownInput]
    score_min: int
    score_max: int
    requires_referral: bool
    explanation: str
    explanation_source: Literal["model", "code"]

    @model_validator(mode="after")
    def _range_is_possible(self) -> Self:
        if not 0 <= self.score_min <= self.score_max:
            raise ValueError("scores must satisfy 0 <= score_min <= score_max")
        return self


class MemoPoint(_Contract):
    text: Text
    codes: list[str]
    # The source_id of each uncertainty reason the point covers, exactly as given; compared
    # whole, because one ID can contain another (CLM-1 in CLM-1.2). Empty if it covers none.
    source_ids: list[str]


class Memo(_Contract):
    """The recommendation LLM's structured output: the underwriter memo (policy memo_contract).

    The summary is the model's own wording, shown apart from the headline as unverified text;
    it must not name a decision.
    """

    summary: Text
    points: list[MemoPoint]


class InformationRequest(_Contract):
    code: str
    request: str
    # The property record_id or claim_id an uncertainty request is about.
    source_id: str | None = None


class ProposedRecommendation(_Contract):
    """The decision, reasons and requests, all chosen by code; the memo explains them."""

    decision: Decision
    # "Refer: score 55; PRIOR_LOSSES, ...", written by code from the decision, score and
    # reason codes, so it can't contradict the decision.
    headline: Text
    reason_codes: list[str]
    uncertainty_reasons: list[UnknownInput]
    information_requests: list[InformationRequest]
    memo: Memo


class GuardrailFinding(_Contract):
    """One guardrail check the proposed recommendation failed."""

    check: Literal["decision_precedence", "reason_codes", "memo_citations", "headline"]
    detail: Text


class FinalRecommendation(_Contract):
    """The proposal as checked by the guardrail.

    The decision is the proposed one when every check passes. Otherwise it is refer: an
    underwriter decides, seeing the proposal and each failed check.
    """

    decision: Decision
    recommendation: ProposedRecommendation
    guardrail_findings: list[GuardrailFinding]


class StageFailure(_Contract):
    """An LLM stage that still failed after its retries; the case escalates (ESC_STAGE_FAILURE)."""

    stage: str
    error_type: str
    message: str


class RecommendationInput(_Contract):
    """Everything the recommendation agent needs for one case, saved once risk scoring is done.

    `source_run_id` names the run that produced it; the policy version and hash let the
    recommendation step refuse an input prepared under a different policy.
    """

    case_id: str
    source_run_id: str
    policy_version: str
    policy_hash: str
    validated_application: ValidatedApplication
    enrichment_data: EnrichmentData
    risk_assessment: RiskAssessment
