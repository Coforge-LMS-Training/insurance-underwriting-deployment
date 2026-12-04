"""Loads the underwriting policy (`data/policy_v1.json`) into typed, read-only objects.

Only the sections the agents use are typed; the loader ignores the others until an agent
needs them. Loading also checks that the code supports everything the policy asks for, so
an unsupported policy fails before any case is processed. Sections that state what the code
does (escalation codes, decision precedence) are compared with it and must match exactly. The
prose contracts (memo, guardrail) describe the code and aren't loaded.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from underwriting.errors import ConfigurationError
from underwriting.schemas import Application, Finding, RiskAssessment

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policy_v1.json"

# The record sources the code looks up (records.RecordsProvider). Both are required:
# risk scoring needs the property record and the claims history.
SUPPORTED_SOURCES = ("property_records", "claims_history")
FIELD_COMPARISON = "application[field] != implied_value"

# The escalation codes the graph sets (policy escalation_reasons).
ESC_INCOMPLETE_APPLICATION = "ESC_INCOMPLETE_APPLICATION"
ESC_MISSING_RECORDS = "ESC_MISSING_RECORDS"
ESC_STAGE_FAILURE = "ESC_STAGE_FAILURE"
ESCALATION_CODES = (ESC_INCOMPLETE_APPLICATION, ESC_MISSING_RECORDS, ESC_STAGE_FAILURE)
# The steps Policy.decide implements, in order, as the policy states them.
DECISION_PRECEDENCE = (
    "Any knockout: deny.",
    "score_min in the deny band: deny.",
    "Any referral trigger, or requires_referral: refer.",
    "Otherwise: the band of the score.",
)

# Code for each finding precondition in the policy, keyed by its exact text.
PRECONDITIONS: dict[str, Callable[[Application, Finding], bool]] = {
    FIELD_COMPARISON: (
        lambda application, finding: (
            getattr(application, str(finding.field)) != finding.implied_value
        )
    ),
    "application.alcohol_sales_pct == 0": (
        lambda application, _: application.alcohol_sales_pct == 0
    ),
    "application.fire_suppression_present == true": (
        lambda application, _: application.fire_suppression_present
    ),
}


class _PolicyModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class RequiredInputs(_PolicyModel):
    application_required_fields: list[str]
    required_sources: list[str]


class FindingCategory(_PolicyModel):
    id: str
    description: str
    fields: list[str]
    allowed_fields: list[str] = []
    precondition: str | None


class FindingStage(_PolicyModel):
    """One stage's closed list of finding categories and the trigger a verified finding raises."""

    source_text: str
    raises: str
    categories: list[FindingCategory]


class FindingCategories(_PolicyModel):
    intake: FindingStage
    enrichment: FindingStage


class ProgramEligibility(_PolicyModel):
    eligible_classes: list[str]
    max_locations: int
    max_annual_revenue_usd: int


# Knockouts and rules are typed by id: each id the code implements has its own model, so a
# policy with an id the code doesn't know fails to load instead of being skipped.


class EligibilityKnockout(_PolicyModel):
    id: Literal["KO_PROGRAM_ELIGIBILITY"]


class AlcoholKnockout(_PolicyModel):
    id: Literal["KO_ALCOHOL_OVER_50"]
    greater_than: int


class SuppressionKnockout(_PolicyModel):
    id: Literal["KO_NO_FIRE_SUPPRESSION"]
    equals: bool


Knockout = Annotated[
    EligibilityKnockout | AlcoholKnockout | SuppressionKnockout, Field(discriminator="id")
]


# A rule adds risk points; it never removes them.
Points = Annotated[int, Field(ge=0)]


class Tier(_PolicyModel):
    min_inclusive: int
    max_exclusive: int | None = None
    max_inclusive: int | None = None
    points: Points

    def contains(self, value: int) -> bool:
        if value < self.min_inclusive:
            return False
        if self.max_exclusive is not None:
            return value < self.max_exclusive
        return self.max_inclusive is None or value <= self.max_inclusive


class LiquorShareRule(_PolicyModel):
    id: Literal["LIQUOR_SHARE"]
    tiers: list[Tier]


class SolidFuelRule(_PolicyModel):
    id: Literal["SOLID_FUEL_COOKING"]
    points: Points


class HoodMaintenanceRule(_PolicyModel):
    id: Literal["HOOD_MAINTENANCE"]
    required_interval_months: dict[str, int]
    points: Points


class NewVentureRule(_PolicyModel):
    id: Literal["NEW_VENTURE"]
    less_than: int
    points: Points


class PropertyProtectionRule(_PolicyModel):
    id: Literal["PROPERTY_PROTECTION"]
    protection_class_at_least: int
    points: Points


class PriorLossesRule(_PolicyModel):
    id: Literal["PRIOR_LOSSES"]
    cooking_fire_cause_code: str
    cause_codes_requiring_classification: list[str | None]
    points_each: dict[str, int]


Rule = Annotated[
    LiquorShareRule
    | SolidFuelRule
    | HoodMaintenanceRule
    | NewVentureRule
    | PropertyProtectionRule
    | PriorLossesRule,
    Field(discriminator="id"),
]
RULE_TYPES = (
    LiquorShareRule,
    SolidFuelRule,
    HoodMaintenanceRule,
    NewVentureRule,
    PropertyProtectionRule,
    PriorLossesRule,
)
KNOCKOUT_TYPES = (EligibilityKnockout, AlcoholKnockout, SuppressionKnockout)


class ReferralTrigger(_PolicyModel):
    id: str


class DecisionBand(_PolicyModel):
    decision: Literal["approve", "refer", "deny"]
    min_inclusive: int
    max_inclusive: int


class EscalationReason(_PolicyModel):
    id: str


class Policy(_PolicyModel):
    policy_id: str
    policy_version: str
    program_eligibility: ProgramEligibility
    required_inputs: RequiredInputs
    loss_lookback_years: int = Field(gt=0)
    knockouts: list[Knockout]
    referral_triggers: list[ReferralTrigger]
    escalation_reasons: list[EscalationReason]
    finding_categories: FindingCategories
    rules: list[Rule]
    score_cap: int = Field(gt=0)
    decision_bands: list[DecisionBand]
    uncertainty_reasons: dict[str, dict[str, str]]
    decision_precedence: list[str]
    information_requests: dict[str, str]
    _content_hash: str | None = PrivateAttr(default=None)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the whole policy file, with key order and whitespace normalized.

        Tells apart two policies with one version number, including an edit to a section this
        model doesn't load (descriptions, notes, the memo contract). Set by `load_policy`.
        """
        if self._content_hash is None:
            raise ConfigurationError("The policy has no content hash; load it with load_policy")
        return self._content_hash

    def rule[R: BaseModel](self, kind: type[R]) -> R:
        """The policy's rule of type `kind`; the validator guarantees there is exactly one."""
        return next(rule for rule in self.rules if isinstance(rule, kind))

    def band(self, score: int) -> str:
        """The decision band a score falls in; the validator guarantees one exists."""
        return next(
            band.decision
            for band in self.decision_bands
            if band.min_inclusive <= score <= band.max_inclusive
        )

    def decide(self, assessment: RiskAssessment, triggers: list[str]) -> str:
        """DECISION_PRECEDENCE, in order; the recommendation and the guardrail share it."""
        if assessment.knockouts or self.band(assessment.score_min) == "deny":
            return "deny"
        if triggers or assessment.requires_referral:
            return "refer"
        return self.band(assessment.score_min)

    @model_validator(mode="after")
    def _supported_by_code(self) -> Self:
        if self.required_inputs.application_required_fields != list(Application.model_fields):
            raise ValueError("application_required_fields differ from the Application form")

        if sorted(self.required_inputs.required_sources) != sorted(SUPPORTED_SOURCES):
            raise ValueError(f"required_sources must be exactly {list(SUPPORTED_SOURCES)}")

        # Code, not the policy, sets these, so an edit would otherwise change nothing.
        if sorted(reason.id for reason in self.escalation_reasons) != sorted(ESCALATION_CODES):
            raise ValueError(f"escalation_reasons must be exactly {list(ESCALATION_CODES)}")
        if self.decision_precedence != list(DECISION_PRECEDENCE):
            raise ValueError(
                "decision_precedence differs from the precedence Policy.decide implements"
            )

        stages = (self.finding_categories.intake, self.finding_categories.enrichment)

        for category in (category for stage in stages for category in stage.categories):
            _check_category(category)
        # Code evaluates every rule and knockout, so each one it implements must be present.
        _require_each_once("rules", self.rules, RULE_TYPES)
        _require_each_once("knockouts", self.knockouts, KNOCKOUT_TYPES)
        _check_bands(self.decision_bands, self.score_cap)
        # The keys the scoring code reads; a misspelled or missing key fails here.
        _require_keys(
            "HOOD_MAINTENANCE.required_interval_months",
            self.rule(HoodMaintenanceRule).required_interval_months,
            {"solid_fuel_cooking", "high_volume_cooking", "default"},
        )
        loss_points = self.rule(PriorLossesRule).points_each
        _require_keys("PRIOR_LOSSES.points_each", loss_points, {"cooking_fire", "other_claim"})
        # An unclassified claim scores other_claim at minimum and cooking_fire at maximum.
        if not 0 <= loss_points["other_claim"] <= loss_points["cooking_fire"]:
            raise ValueError("PRIOR_LOSSES needs 0 <= other_claim <= cooking_fire points")
        _require_keys(
            "uncertainty_reasons", self.uncertainty_reasons, {"PROPERTY_PROTECTION", "PRIOR_LOSSES"}
        )
        _require_keys(
            "uncertainty_reasons.PROPERTY_PROTECTION",
            self.uncertainty_reasons["PROPERTY_PROTECTION"],
            {"sprinklered", "protection_class"},
        )
        _require_keys(
            "uncertainty_reasons.PRIOR_LOSSES",
            self.uncertainty_reasons["PRIOR_LOSSES"],
            {"unclassified_claim"},
        )
        trigger_ids = {trigger.id for trigger in self.referral_triggers}
        if {stage.raises for stage in stages} - trigger_ids:
            raise ValueError("a finding stage raises a trigger missing from referral_triggers")
        # A referral asks for information for every reason it cites.
        uncertainty_codes = {
            code for codes in self.uncertainty_reasons.values() for code in codes.values()
        }
        needs_request = {rule.id for rule in self.rules} | trigger_ids | uncertainty_codes
        missing = needs_request - set(self.information_requests)
        if missing:
            raise ValueError(f"information_requests has no entry for {sorted(missing)}")
        return self


def _require_keys(name: str, mapping: dict, keys: set[str]) -> None:
    if set(mapping) != keys:
        raise ValueError(f"{name} must have exactly the keys {sorted(keys)}")


def _require_each_once(section: str, items: list, types: tuple[type, ...]) -> None:
    for kind in types:
        if sum(isinstance(item, kind) for item in items) != 1:
            raise ValueError(f"{section} must contain {kind.__name__} exactly once")


def _check_bands(bands: list[DecisionBand], score_cap: int) -> None:
    """Approve, refer and deny, once each and in that order, covering 0 to score_cap."""
    ordered = sorted(bands, key=lambda band: band.min_inclusive)
    if [band.decision for band in ordered] != ["approve", "refer", "deny"]:
        raise ValueError("decision_bands must be approve, refer, deny in order of score")
    expected_start = 0
    for band in ordered:
        if band.min_inclusive != expected_start or band.max_inclusive < band.min_inclusive:
            raise ValueError("decision_bands must cover 0 to score_cap without gaps")
        expected_start = band.max_inclusive + 1
    if expected_start != score_cap + 1:
        raise ValueError("decision_bands must end at score_cap")


def _check_category(category: FindingCategory) -> None:
    """Check that the code can verify every finding the category allows."""
    if category.precondition and category.precondition not in PRECONDITIONS:
        raise ValueError(f"precondition {category.precondition!r} of {category.id} has no code")
    if category.precondition == FIELD_COMPARISON and not {"field", "implied_value"} <= set(
        category.fields
    ):
        raise ValueError(f"{category.id} compares a field but doesn't report field and value")
    if "field" in category.fields:
        answers = [
            name
            for name in category.allowed_fields
            if name in Application.model_fields
            and Application.model_fields[name].annotation is bool
        ]
        if not category.allowed_fields or answers != category.allowed_fields:
            raise ValueError(
                f"allowed_fields of {category.id} must be yes/no answers on the application"
            )


def load_policy(path: Path = DEFAULT_POLICY_PATH) -> Policy:
    try:
        text = path.read_text(encoding="utf-8")
        policy = Policy.model_validate_json(text)
    except (OSError, ValidationError) as error:
        raise ConfigurationError(f"Invalid policy file {path}: {error}") from error
    canonical = json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    policy._content_hash = hashlib.sha256(canonical.encode()).hexdigest()
    return policy
