"""The guardrail: code that checks a proposed recommendation before it becomes final.

A proposal that breaks the policy's decision precedence, or cites a reason not recorded for the
case, is never final as proposed: the decision becomes refer, so an underwriter decides, and
each failed check is listed. A forced referral is a business outcome, returned as data.
"""

from underwriting.policy import Policy
from underwriting.schemas import (
    EnrichmentData,
    FinalRecommendation,
    GuardrailFinding,
    ProposedRecommendation,
    RiskAssessment,
    ValidatedApplication,
)


def check_recommendation(
    proposed: ProposedRecommendation,
    *,
    validated: ValidatedApplication,
    enrichment: EnrichmentData,
    assessment: RiskAssessment,
    policy: Policy,
) -> FinalRecommendation:
    """Check the decision against the policy and every cited reason against the case."""
    triggers = [*validated.referral_triggers, *enrichment.referral_triggers]
    expected = policy.decide(assessment, triggers)
    recorded = _recorded_reasons(assessment, triggers, expected)
    cited = {code for point in proposed.memo.points for code in point.codes}

    findings: list[GuardrailFinding] = []
    if proposed.decision != expected:
        findings.append(
            GuardrailFinding(
                check="decision_precedence",
                detail=f"proposed {proposed.decision}; the decision precedence gives {expected}",
            )
        )
    if unrecorded := sorted(set(proposed.reason_codes) - recorded):
        findings.append(
            GuardrailFinding(
                check="reason_codes", detail=f"reasons not recorded for this case: {unrecorded}"
            )
        )
    if uncited := sorted(cited - recorded):
        findings.append(
            GuardrailFinding(
                check="memo_citations",
                detail=f"the memo cites codes not recorded for this case: {uncited}",
            )
        )
    if not proposed.headline.startswith(f"{proposed.decision.capitalize()}: "):
        findings.append(
            GuardrailFinding(
                check="headline",
                detail=f"the headline doesn't name the proposed decision, {proposed.decision}",
            )
        )
    return FinalRecommendation(
        decision="refer" if findings else proposed.decision,
        recommendation=proposed,
        guardrail_findings=findings,
    )


def _recorded_reasons(assessment: RiskAssessment, triggers: list[str], decision: str) -> set[str]:
    """What this case can cite: knockouts, referral triggers, rules that scored points, and
    the uncertainty reasons when a score range across bands is what refers the case."""
    uncertain = decision == "refer" and assessment.requires_referral
    return {
        *assessment.knockouts,
        *triggers,
        *(rule.rule_id for rule in assessment.rule_results if rule.points_min > 0),
        *(unknown.reason_code for unknown in assessment.unknowns if uncertain),
    }
