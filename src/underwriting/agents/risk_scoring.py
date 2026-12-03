"""Risk-scoring agent: evaluates every knockout and rule; the LLM classifies generic fire claims."""

import json
from collections import Counter
from pathlib import Path

from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import (
    AlcoholKnockout,
    EligibilityKnockout,
    HoodMaintenanceRule,
    Knockout,
    LiquorShareRule,
    NewVentureRule,
    Policy,
    PriorLossesRule,
    PropertyProtectionRule,
    Rule,
    SolidFuelRule,
    SuppressionKnockout,
)
from underwriting.schemas import (
    Application,
    Claim,
    ClaimClassification,
    DiscardedClassification,
    EnrichmentData,
    PropertyRecord,
    RiskAssessment,
    RuleResult,
    ScoringReasoning,
    UnknownInput,
)

PROMPT_VERSION = "risk_scoring_v1"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / f"{PROMPT_VERSION}.md"


async def risk_scoring_agent(
    application: Application,
    enrichment: EnrichmentData,
    *,
    policy: Policy,
    model: ModelAdapter,
    record_usage: UsageSink,
) -> RiskAssessment:
    """Score the case: knockouts, all six rules, and a score range for unknown inputs.

    The model classifies claims whose cause code needs it (each answer must quote the
    claim) and explains the score; code computes every point. Model errors propagate, so
    the pipeline can retry or escalate them.
    """
    property_record, claims = enrichment.property_record, enrichment.claims_in_lookback
    # The None checks repeat records_complete so type checkers can narrow both values.
    if not enrichment.records_complete or property_record is None or claims is None:
        # A routing bug, not a business outcome: missing records escalate after enrichment.
        raise ValueError("risk scoring needs both records; this case should have escalated")

    prior_losses = policy.rule(PriorLossesRule)
    generic = [
        claim
        for claim in claims
        if claim.cause_code in prior_losses.cause_codes_requiring_classification
    ]
    to_classify = [claim for claim in generic if claim.description]
    knockouts = [ko.id for ko in policy.knockouts if _knocked_out(ko, application, policy)]
    # The rules that don't depend on the model, so it can explain what drives the score.
    known = [
        _score(rule, application, property_record, claims, {}, policy)[0]
        for rule in policy.rules
        if not isinstance(rule, PriorLossesRule)
    ]
    prompt = Prompt(
        system=PROMPT_PATH.read_text(encoding="utf-8"),
        user=_user_prompt(application, knockouts, known, prior_losses, claims, generic),
    )
    reasoning = await model.generate(ScoringReasoning, prompt, record_usage=record_usage)

    verified, discarded = _verify(reasoning.classifications, to_classify)
    cooking = {c.claim_id: bool(c.cooking_fire) for c in verified}
    results, unknowns = [], []
    for rule in policy.rules:
        result, rule_unknowns = _score(rule, application, property_record, claims, cooking, policy)
        results.append(result)
        unknowns.extend(rule_unknowns)

    score_min = min(policy.score_cap, sum(r.points_min for r in results))
    score_max = min(policy.score_cap, sum(r.points_max for r in results))
    # The model explained the score before code checked its classifications, so it may
    # repeat a rejected cause or describe an unresolved claim as settled.
    explanation, source = reasoning.explanation, "model"
    unresolved = any(u.rule_id == prior_losses.id for u in unknowns)
    if unresolved or any(d.classification.cooking_fire is not None for d in discarded):
        explanation, source = _code_explanation(results, unknowns), "code"
    return RiskAssessment(
        knockouts=knockouts,
        rule_results=results,
        classifications=verified,
        discarded_classifications=discarded,
        unknowns=unknowns,
        score_min=score_min,
        score_max=score_max,
        requires_referral=policy.band(score_min) != policy.band(score_max),
        explanation=explanation,
        explanation_source=source,
    )


def _code_explanation(results: list[RuleResult], unknowns: list[UnknownInput]) -> str:
    """A plain account of the verified result, used when the model's can't be trusted."""
    scored = sorted((r for r in results if r.points_max), key=lambda r: -r.points_max)
    parts = [
        f"{r.rule_id} {r.points_min}" + (f"-{r.points_max}" if r.points_max != r.points_min else "")
        for r in scored
    ]
    text = f"Points come from {', '.join(parts)}." if parts else "No rule adds points."
    if unknowns:
        unresolved = ", ".join(f"{u.source_id} ({u.reason_code})" for u in unknowns)
        text += f" Unresolved: {unresolved}."
    return text + " Written by code from the verified result."


def _knocked_out(knockout: Knockout, application: Application, policy: Policy) -> bool:
    match knockout:
        case EligibilityKnockout():
            program = policy.program_eligibility
            return (
                application.business_class not in program.eligible_classes
                or application.locations > program.max_locations
                or application.annual_revenue > program.max_annual_revenue_usd
            )
        case AlcoholKnockout(greater_than=limit):
            return application.alcohol_sales_pct > limit
        case SuppressionKnockout(equals=value):
            return application.fire_suppression_present == value


def _score(
    rule: Rule,
    application: Application,
    property_record: PropertyRecord,
    claims: list[Claim],
    cooking: dict[str, bool],
    policy: Policy,
) -> tuple[RuleResult, list[UnknownInput]]:
    """Points for one rule, and the unknown inputs that widen its range."""
    unknowns: list[UnknownInput] = []
    match rule:
        case LiquorShareRule(tiers=tiers):
            points = next((t.points for t in tiers if t.contains(application.alcohol_sales_pct)), 0)
            low = high = points
        case SolidFuelRule(points=points):
            low = high = points if application.solid_fuel_cooking else 0
        case HoodMaintenanceRule(required_interval_months=intervals, points=points):
            # The strictest interval that applies to the cooking type.
            required = intervals["default"]
            if application.solid_fuel_cooking:
                required = min(required, intervals["solid_fuel_cooking"])
            if application.high_volume_cooking:
                required = min(required, intervals["high_volume_cooking"])
            low = high = points if application.hood_cleaning_interval_months > required else 0
        case NewVentureRule(less_than=limit, points=points):
            low = high = points if application.years_in_business < limit else 0
        case PropertyProtectionRule():
            low, high, unknowns = _property_protection(rule, property_record, policy)
        case PriorLossesRule():
            low, high, unknowns = _prior_losses(rule, claims, cooking, policy)
    return RuleResult(rule_id=rule.id, points_min=low, points_max=high), unknowns


def _property_protection(
    rule: PropertyProtectionRule, record: PropertyRecord, policy: Policy
) -> tuple[int, int, list[UnknownInput]]:
    weak_class = (
        record.protection_class is not None
        and record.protection_class >= rule.protection_class_at_least
    )
    if record.sprinklered is False or weak_class:
        return rule.points, rule.points, []
    # Not established either way: a missing value could still make the rule fire.
    codes = policy.uncertainty_reasons["PROPERTY_PROTECTION"]
    unknowns = [
        UnknownInput(rule_id=rule.id, reason_code=code, source_id=record.record_id)
        for value, code in (
            (record.sprinklered, codes["sprinklered"]),
            (record.protection_class, codes["protection_class"]),
        )
        if value is None
    ]
    return 0, (rule.points if unknowns else 0), unknowns


def _prior_losses(
    rule: PriorLossesRule, claims: list[Claim], cooking: dict[str, bool], policy: Policy
) -> tuple[int, int, list[UnknownInput]]:
    cooking_fire, other_claim = rule.points_each["cooking_fire"], rule.points_each["other_claim"]
    low = high = 0
    unknowns = []
    for claim in claims:
        if claim.cause_code == rule.cooking_fire_cause_code:
            low, high = low + cooking_fire, high + cooking_fire
        elif claim.cause_code not in rule.cause_codes_requiring_classification:
            low, high = low + other_claim, high + other_claim
        elif claim.claim_id in cooking:
            claim_points = cooking_fire if cooking[claim.claim_id] else other_claim
            low, high = low + claim_points, high + claim_points
        else:
            low, high = low + other_claim, high + cooking_fire
            unknowns.append(
                UnknownInput(
                    rule_id=rule.id,
                    reason_code=policy.uncertainty_reasons["PRIOR_LOSSES"]["unclassified_claim"],
                    source_id=claim.claim_id,
                )
            )
    return low, high, unknowns


def _verify(
    classifications: list[ClaimClassification], to_classify: list[Claim]
) -> tuple[list[ClaimClassification], list[DiscardedClassification]]:
    """Keep classifications that answer for a claim needing one, quoting its description."""
    descriptions = {claim.claim_id: claim.description or "" for claim in to_classify}
    answers_per_claim = Counter(c.claim_id for c in classifications)
    verified, discarded = [], []
    for classification in classifications:
        reason = _discard_reason(classification, descriptions, answers_per_claim)
        if reason is None:
            verified.append(classification)
        else:
            discarded.append(DiscardedClassification(classification=classification, reason=reason))
    return verified, discarded


def _discard_reason(
    classification: ClaimClassification,
    descriptions: dict[str, str],
    answers_per_claim: Counter[str],
) -> str | None:
    if classification.claim_id not in descriptions:
        return f"{classification.claim_id!r} is not a claim that needs classification"
    if answers_per_claim[classification.claim_id] > 1:
        return "the claim was classified more than once"
    if classification.cooking_fire is None:
        return "the model could not establish the cause"
    quote = classification.quote or ""
    if not quote.strip() or quote not in descriptions[classification.claim_id]:
        return "the quote is not verbatim in the claim description"
    return None


def _user_prompt(
    application: Application,
    knockouts: list[str],
    known: list[RuleResult],
    prior_losses: PriorLossesRule,
    claims: list[Claim],
    generic: list[Claim],
) -> str:
    # One JSON object: JSON escaping keeps each claim's text inside its own string.
    generic_ids = {claim.claim_id for claim in generic}
    data = {
        "application_fields": application.model_dump(mode="json", exclude={"business_description"}),
        "knockouts": knockouts,
        "rule_points": {r.rule_id: [r.points_min, r.points_max] for r in known},
        "prior_loss_points": prior_losses.points_each,
        "scored_claims": [
            {"claim_id": claim.claim_id, "cause_code": claim.cause_code}
            for claim in claims
            if claim.claim_id not in generic_ids
        ],
        # Generic claims with no description: nothing to classify, so they stay unresolved.
        "unresolved_claims": [
            {"claim_id": claim.claim_id, "cause_code": claim.cause_code}
            for claim in generic
            if not claim.description
        ],
        "claims_to_classify": [
            {
                "claim_id": claim.claim_id,
                "cause_code": claim.cause_code,
                "description": claim.description,
            }
            for claim in generic
            if claim.description
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False)
