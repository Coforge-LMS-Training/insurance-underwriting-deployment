"""The guardrail: code that checks a proposed recommendation before it becomes final.

A proposal that breaks the policy's decision precedence, or cites a reason not recorded for the
case, is never final as proposed: the guardrail forces a referral and lists what failed.
"""

import json
from pathlib import Path

import pytest

from underwriting.guardrail import check_recommendation
from underwriting.policy import load_policy
from underwriting.schemas import (
    Application,
    ClaimsHistory,
    EnrichmentData,
    FinalRecommendation,
    Memo,
    MemoPoint,
    PropertyRecord,
    ProposedRecommendation,
    RiskAssessment,
    RuleResult,
    UnknownInput,
    ValidatedApplication,
)

POLICY = load_policy()
CASES = json.loads((Path(__file__).parents[2] / "data" / "applications.json").read_text())["cases"]
APPLICATION = Application.model_validate(CASES["APP-002"]["application"])
SUMMARY = "The case summary in one sentence."

# Rule points as (points_min, points_max), in policy order.
APP_002_POINTS = {
    "LIQUOR_SHARE": (5, 5),
    "SOLID_FUEL_COOKING": (10, 10),
    "HOOD_MAINTENANCE": (15, 15),
    "NEW_VENTURE": (0, 0),
    "PROPERTY_PROTECTION": (5, 5),
    "PRIOR_LOSSES": (20, 20),
}
APP_002_REASONS = [
    "PRIOR_LOSSES",
    "HOOD_MAINTENANCE",
    "SOLID_FUEL_COOKING",
    "LIQUOR_SHARE",
    "PROPERTY_PROTECTION",
]
NOTHING_FIRED = dict.fromkeys(APP_002_POINTS, (0, 0))
# APP-003: 75 points, in the deny band.
APP_003_POINTS = APP_002_POINTS | {
    "LIQUOR_SHARE": (15, 15),
    "NEW_VENTURE": (15, 15),
    "PROPERTY_PROTECTION": (0, 0),
}
APP_003_REASONS = [
    "PRIOR_LOSSES",
    "LIQUOR_SHARE",
    "HOOD_MAINTENANCE",
    "NEW_VENTURE",
    "SOLID_FUEL_COOKING",
]
# 20 points, in the approve band.
LOW_SCORE = NOTHING_FIRED | {"LIQUOR_SHARE": (5, 5), "HOOD_MAINTENANCE": (15, 15)}
LOW_SCORE_REASONS = ["HOOD_MAINTENANCE", "LIQUOR_SHARE"]
# 30 verified points plus unknown sprinkler status: 30-35 crosses approve and refer.
SPRINKLER_UNKNOWN = APP_002_POINTS | {"PROPERTY_PROTECTION": (0, 5), "PRIOR_LOSSES": (0, 0)}
UNKNOWN_SPRINKLERS = UnknownInput(
    rule_id="PROPERTY_PROTECTION", reason_code="UNC_SPRINKLER_STATUS", source_id="PROP-BUS-002"
)
SPRINKLER_REASONS = ["HOOD_MAINTENANCE", "SOLID_FUEL_COOKING", "LIQUOR_SHARE"]
# APP-002 with its fire unclassified: 45-55 stays in the refer band, so it is no reason.
FIRE_UNKNOWN = APP_002_POINTS | {"PRIOR_LOSSES": (10, 20)}
UNKNOWN_FIRE = UnknownInput(
    rule_id="PRIOR_LOSSES", reason_code="UNC_CLAIM_CAUSE", source_id="CLM-002-01"
)
# APP-003 with its fire unclassified: 65-75 lies wholly in the deny band (DOMAIN.md).
DENY_RANGE = APP_003_POINTS | {"PRIOR_LOSSES": (10, 20)}


def _assessment(
    points: dict[str, tuple[int, int]] = APP_002_POINTS,
    *,
    knockouts: tuple[str, ...] = (),
    unknowns: tuple[UnknownInput, ...] = (),
) -> RiskAssessment:
    """An assessment with these rule points; scores and referral follow from the policy."""
    score_min = min(POLICY.score_cap, sum(low for low, _ in points.values()))
    score_max = min(POLICY.score_cap, sum(high for _, high in points.values()))
    return RiskAssessment(
        knockouts=list(knockouts),
        rule_results=[
            RuleResult(rule_id=rule_id, points_min=low, points_max=high)
            for rule_id, (low, high) in points.items()
        ],
        classifications=[],
        discarded_classifications=[],
        unknowns=list(unknowns),
        score_min=score_min,
        score_max=score_max,
        requires_referral=POLICY.band(score_min) != POLICY.band(score_max),
        explanation="Code and model explanation of the score.",
        explanation_source="model",
    )


def _proposal(
    decision: str,
    reasons: list[str],
    *,
    memo_codes: list[str] | None = None,
    headline: str | None = None,
) -> ProposedRecommendation:
    """A proposal whose memo has one point per cited code (by default, each reason)."""
    codes = reasons if memo_codes is None else memo_codes
    return ProposedRecommendation(
        decision=decision,
        headline=headline or f"{decision.capitalize()}: {SUMMARY}",
        reason_codes=reasons,
        uncertainty_reasons=[],
        information_requests=[],
        memo=Memo(
            summary=SUMMARY,
            points=[
                MemoPoint(text=f"The facts behind {code}.", codes=[code], source_ids=[])
                for code in codes
            ],
        ),
    )


def _check(
    proposal: ProposedRecommendation,
    assessment: RiskAssessment | None = None,
    *,
    intake_triggers: tuple[str, ...] = (),
    enrichment_triggers: tuple[str, ...] = (),
) -> FinalRecommendation:
    validated = ValidatedApplication(
        application=APPLICATION,
        business_summary=SUMMARY,
        findings=[],
        discarded_findings=[],
        referral_triggers=list(intake_triggers),
    )
    enrichment = EnrichmentData(
        property_record=PropertyRecord(record_id="PROP-BUS-002", sprinklered=False),
        claims_history=ClaimsHistory(record_id="LOSS-BUS-002", claims=[]),
        missing_sources=[],
        claims_in_lookback=[],
        undeclared_claims=0,
        findings=[],
        discarded_findings=[],
        referral_triggers=list(enrichment_triggers),
    )
    return check_recommendation(
        proposal,
        validated=validated,
        enrichment=enrichment,
        assessment=assessment or _assessment(),
        policy=POLICY,
    )


def _checks(final: FinalRecommendation) -> list[str]:
    return [finding.check for finding in final.guardrail_findings]


# A consistent proposal becomes final as proposed


@pytest.mark.parametrize(
    "proposal, assessment, expected",
    [
        (_proposal("approve", []), _assessment(NOTHING_FIRED), "approve"),
        (_proposal("refer", APP_002_REASONS), _assessment(), "refer"),
        (_proposal("deny", APP_003_REASONS), _assessment(APP_003_POINTS), "deny"),
    ],
    ids=["approve", "refer", "deny"],
)
def test_guardrail_consistent_proposal_keeps_its_decision(proposal, assessment, expected):
    assert _check(proposal, assessment).decision == expected


def test_guardrail_consistent_proposal_has_no_findings():
    assert _check(_proposal("refer", APP_002_REASONS)).guardrail_findings == []


def test_guardrail_final_recommendation_keeps_the_proposal():
    proposal = _proposal("refer", APP_002_REASONS)

    final = _check(proposal)

    assert final.recommendation == proposal


def test_guardrail_deny_band_with_referral_trigger_stays_deny():
    # Precedence: score_min in the deny band outranks a referral trigger.
    proposal = _proposal("deny", ["RT_RECORDS_DISCREPANCY", *APP_003_REASONS])

    final = _check(
        proposal, _assessment(APP_003_POINTS), enrichment_triggers=("RT_RECORDS_DISCREPANCY",)
    )

    assert final.decision == "deny"


def test_guardrail_referral_trigger_from_intake_is_a_recorded_reason():
    proposal = _proposal("refer", ["RT_APPLICATION_INCONSISTENCY", *LOW_SCORE_REASONS])

    final = _check(
        proposal, _assessment(LOW_SCORE), intake_triggers=("RT_APPLICATION_INCONSISTENCY",)
    )

    assert final.guardrail_findings == []


def test_guardrail_uncertainty_reason_of_range_referral_is_a_recorded_reason():
    # 30-35 crosses approve and refer, so the unknown sprinkler status is why it refers.
    proposal = _proposal("refer", [*SPRINKLER_REASONS, "UNC_SPRINKLER_STATUS"])
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    final = _check(proposal, assessment)

    assert final.guardrail_findings == []


# A decision that breaks the policy's decision precedence is forced to refer

PRECEDENCE_BREACHES = [
    # 55 is in the refer band.
    (_proposal("approve", APP_002_REASONS), _assessment(), ()),
    # A referral trigger refers a score in the approve band.
    (
        _proposal("approve", ["RT_RECORDS_DISCREPANCY", *LOW_SCORE_REASONS]),
        _assessment(LOW_SCORE),
        ("RT_RECORDS_DISCREPANCY",),
    ),
    # A score range across bands refers.
    (
        _proposal("approve", SPRINKLER_REASONS),
        _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,)),
        (),
    ),
    # 20 is in the approve band.
    (_proposal("deny", LOW_SCORE_REASONS), _assessment(LOW_SCORE), ()),
    # Any knockout denies.
    (
        _proposal("refer", ["KO_NO_FIRE_SUPPRESSION", *APP_002_REASONS]),
        _assessment(knockouts=("KO_NO_FIRE_SUPPRESSION",)),
        (),
    ),
    # A knockout denies even a score in the approve band.
    (
        _proposal("approve", ["KO_ALCOHOL_OVER_50", *LOW_SCORE_REASONS]),
        _assessment(LOW_SCORE, knockouts=("KO_ALCOHOL_OVER_50",)),
        (),
    ),
    # 65-75 doesn't cross bands: it is a denial, not a range referral.
    (
        _proposal("refer", APP_003_REASONS),
        _assessment(DENY_RANGE, unknowns=(UNKNOWN_FIRE,)),
        (),
    ),
]
PRECEDENCE_BREACH_IDS = [
    "approve_in_refer_band",
    "approve_despite_trigger",
    "approve_range_across_bands",
    "deny_in_approve_band",
    "refer_despite_knockout",
    "approve_despite_knockout",
    "refer_range_in_deny_band",
]


@pytest.mark.parametrize(
    "proposal, assessment, triggers", PRECEDENCE_BREACHES, ids=PRECEDENCE_BREACH_IDS
)
def test_guardrail_decision_breaking_precedence_is_forced_to_refer(proposal, assessment, triggers):
    final = _check(proposal, assessment, enrichment_triggers=triggers)

    assert final.decision == "refer"


@pytest.mark.parametrize(
    "proposal, assessment, triggers", PRECEDENCE_BREACHES, ids=PRECEDENCE_BREACH_IDS
)
def test_guardrail_decision_breaking_precedence_is_reported(proposal, assessment, triggers):
    final = _check(proposal, assessment, enrichment_triggers=triggers)

    assert _checks(final) == ["decision_precedence"]


# DOMAIN.md's decision precedence, with each expected decision taken from its examples rather
# than from policy.decide, which recommendation and guardrail share


@pytest.mark.parametrize(
    "proposal, assessment, triggers, expected",
    [
        (
            _proposal("deny", ["KO_NO_FIRE_SUPPRESSION", *LOW_SCORE_REASONS]),
            _assessment(LOW_SCORE, knockouts=("KO_NO_FIRE_SUPPRESSION",)),
            (),
            "deny",
        ),
        (
            _proposal(
                "deny", ["KO_PROGRAM_ELIGIBILITY", "RT_RECORDS_DISCREPANCY", *APP_002_REASONS]
            ),
            _assessment(knockouts=("KO_PROGRAM_ELIGIBILITY",)),
            ("RT_RECORDS_DISCREPANCY",),
            "deny",
        ),
        (
            _proposal("refer", [*SPRINKLER_REASONS, "UNC_SPRINKLER_STATUS"]),
            _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,)),
            (),
            "refer",
        ),
        (
            _proposal("deny", APP_003_REASONS),
            _assessment(DENY_RANGE, unknowns=(UNKNOWN_FIRE,)),
            (),
            "deny",
        ),
        (
            _proposal("refer", APP_002_REASONS),
            _assessment(FIRE_UNKNOWN, unknowns=(UNKNOWN_FIRE,)),
            (),
            "refer",
        ),
    ],
    ids=[
        "knockout_outranks_approve_band_score",
        "knockout_outranks_referral_trigger",
        "range_30_35_across_bands_refers",
        "range_65_75_in_deny_band_denies",
        "range_45_55_in_refer_band_refers",
    ],
)
def test_guardrail_domain_precedence_example_is_final_as_proposed(
    proposal, assessment, triggers, expected
):
    final = _check(proposal, assessment, enrichment_triggers=triggers)

    assert (final.decision, _checks(final)) == (expected, [])


# A reason or citation that was not recorded for the case forces a referral


@pytest.mark.parametrize(
    "proposal, assessment",
    [
        # NEW_VENTURE scored 0 points for APP-002.
        (_proposal("refer", [*APP_002_REASONS, "NEW_VENTURE"], memo_codes=APP_002_REASONS), None),
        # No stage raised this trigger.
        (
            _proposal(
                "refer",
                ["RT_APPLICATION_INCONSISTENCY", *APP_002_REASONS],
                memo_codes=APP_002_REASONS,
            ),
            None,
        ),
        # 45-55 stays in the refer band, so the unclassified fire is no reason.
        (
            _proposal("refer", [*APP_002_REASONS, "UNC_CLAIM_CAUSE"], memo_codes=APP_002_REASONS),
            _assessment(FIRE_UNKNOWN, unknowns=(UNKNOWN_FIRE,)),
        ),
    ],
    ids=["rule_that_did_not_fire", "trigger_not_raised", "uncertainty_within_one_band"],
)
def test_guardrail_unrecorded_reason_code_is_reported(proposal, assessment):
    assert _checks(_check(proposal, assessment)) == ["reason_codes"]


def test_guardrail_denial_with_unrecorded_reason_code_is_forced_to_refer():
    # PROPERTY_PROTECTION scored 0 points for APP-003.
    proposal = _proposal(
        "deny", [*APP_003_REASONS, "PROPERTY_PROTECTION"], memo_codes=APP_003_REASONS
    )

    final = _check(proposal, _assessment(APP_003_POINTS))

    assert final.decision == "refer"


def test_guardrail_memo_citing_unrecorded_code_is_reported():
    proposal = _proposal("refer", APP_002_REASONS, memo_codes=["PRIOR_LOSSES", "NEW_VENTURE"])

    assert _checks(_check(proposal)) == ["memo_citations"]


def test_guardrail_approval_with_memo_citing_unrecorded_code_is_forced_to_refer():
    proposal = _proposal("approve", LOW_SCORE_REASONS, memo_codes=["PRIOR_LOSSES"])

    final = _check(proposal, _assessment(LOW_SCORE))

    assert final.decision == "refer"


def test_guardrail_headline_naming_another_decision_is_reported():
    proposal = _proposal("refer", APP_002_REASONS, headline=f"Approve: {SUMMARY}")

    assert _checks(_check(proposal)) == ["headline"]


def test_guardrail_forced_referral_lists_every_failed_check():
    proposal = _proposal("approve", APP_002_REASONS, memo_codes=["PRIOR_LOSSES", "NEW_VENTURE"])

    assert _checks(_check(proposal)) == ["decision_precedence", "memo_citations"]
