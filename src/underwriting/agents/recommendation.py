"""Recommendation agent: code decides; the LLM writes the underwriter memo, which code checks."""

import json
import re
from pathlib import Path

from underwriting.config import Provider
from underwriting.errors import StructuredOutputError
from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import Policy
from underwriting.schemas import (
    EnrichmentData,
    InformationRequest,
    Memo,
    ProposedRecommendation,
    RiskAssessment,
    UnknownInput,
    ValidatedApplication,
)

# v3 lists the forbidden summary words: v2 asked for "referral triggers", so a clean case's
# "no referral triggers" summary failed the decision-word check on every attempt.
PROMPT_VERSION = "recommendation_v3"
# For small local models, which tend to name the decision in the summary: the same memo
# contract, with the forbidden words listed and the summary framed as the risk factors.
LOCAL_PROMPT_VERSION = "recommendation_local_v1"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def prompt_version_for(provider: Provider) -> str:
    """The local-model prompt on-prem; the Claude prompt for every hosted provider."""
    return LOCAL_PROMPT_VERSION if provider == "ollama" else PROMPT_VERSION


# Word forms that name a decision ("Refer", "referred", "referral", ...). The memo summary
# may use none of them, so the model's own wording doesn't state a decision of its own.
DECISION_WORDS = {
    "approve": re.compile(r"\bapprov(e|es|ed|al)\b", re.IGNORECASE),
    "refer": re.compile(r"\brefer(s|red|ral|ring)?\b", re.IGNORECASE),
    "deny": re.compile(r"\b(deny|denies|denied|denial)\b", re.IGNORECASE),
}


async def recommendation_agent(
    validated: ValidatedApplication,
    enrichment: EnrichmentData,
    assessment: RiskAssessment,
    *,
    policy: Policy,
    model: ModelAdapter,
    record_usage: UsageSink,
    prompt_version: str = PROMPT_VERSION,
) -> ProposedRecommendation:
    """Apply decision precedence, list the reasons and requests, and have the model explain them.

    The decision, headline, reason codes and information requests come from code. The
    memo must cite only recorded reasons and name each unresolved record, or
    StructuredOutputError is raised so the pipeline can retry. Model errors propagate in the
    same way.
    """
    if not enrichment.records_complete:
        # A routing bug, not a business outcome: missing records escalate after enrichment.
        raise ValueError("recommendation needs both records; this case should have escalated")
    triggers = list(dict.fromkeys([*validated.referral_triggers, *enrichment.referral_triggers]))
    decision = policy.decide(assessment, triggers)
    # Uncertainty is a reason only when it is what makes the case a referral.
    uncertainty = (
        assessment.unknowns if decision == "refer" and assessment.requires_referral else []
    )
    # Stable sort: rules with equal points keep their policy order.
    fired = sorted(
        (r for r in assessment.rule_results if r.points_min > 0), key=lambda r: -r.points_min
    )
    reason_codes = [
        *assessment.knockouts,
        *triggers,
        *(r.rule_id for r in fired),
        *dict.fromkeys(u.reason_code for u in uncertainty),
    ]
    requests = _requests(reason_codes, uncertainty, policy) if decision == "refer" else []

    prompt = Prompt(
        system=(PROMPTS_DIR / f"{prompt_version}.md").read_text(encoding="utf-8"),
        user=_user_prompt(validated, enrichment, assessment, decision, reason_codes, uncertainty),
    )
    memo = await model.generate(Memo, prompt, record_usage=record_usage)
    problem = _memo_problem(memo, reason_codes, uncertainty)
    if problem:
        raise StructuredOutputError(f"memo breaks the memo contract: {problem}")

    return ProposedRecommendation(
        decision=decision,
        headline=_headline(decision, assessment, reason_codes),
        reason_codes=reason_codes,
        uncertainty_reasons=uncertainty,
        information_requests=requests,
        memo=memo,
    )


def _headline(decision: str, assessment: RiskAssessment, reason_codes: list[str]) -> str:
    """The decision, score and reasons, all from code: the model's summary is kept out of it,
    so the headline can't contradict the decision or name something that wasn't scored."""
    low, high = assessment.score_min, assessment.score_max
    score = f"score {low}" if low == high else f"score {low}-{high}"
    return f"{decision.capitalize()}: {score}; {', '.join(reason_codes) or 'no risk factor fired'}"


def _requests(
    reason_codes: list[str], uncertainty: list[UnknownInput], policy: Policy
) -> list[InformationRequest]:
    """One request per reason, then one per unknown input, naming the record it is about."""
    uncertainty_codes = {u.reason_code for u in uncertainty}
    requests = [
        InformationRequest(code=code, request=policy.information_requests[code])
        for code in reason_codes
        if code not in uncertainty_codes
    ]
    requests += [
        InformationRequest(
            code=u.reason_code,
            request=policy.information_requests[u.reason_code].replace("{claim_id}", u.source_id),
            source_id=u.source_id,
        )
        for u in uncertainty
    ]
    return requests


def _memo_problem(
    memo: Memo, reason_codes: list[str], uncertainty: list[UnknownInput]
) -> str | None:
    if any(words.search(memo.summary) for words in DECISION_WORDS.values()):
        return "the summary names a decision; code decides and writes the headline"
    if not reason_codes and memo.points:
        return "a clean approval has no points"
    for point in memo.points:
        if not point.codes:
            return "a point cites no reason code"
        unrecorded = set(point.codes) - set(reason_codes)
        if unrecorded:
            return f"a point cites unrecorded codes {sorted(unrecorded)}"
        # A listed ID must be an unknown input whose code this point cites, so the memo
        # can't attach a record or claim that wasn't found unresolved.
        cited = {u.source_id for u in uncertainty if u.reason_code in point.codes}
        unexplained = set(point.source_ids) - cited
        if unexplained:
            return f"a point lists source IDs without a cited uncertainty {sorted(unexplained)}"
    # Each unknown input needs a point that cites its code and lists its record or claim:
    # two unresolved claims share one code, so the code alone can't show both were covered.
    omitted = [
        f"{u.reason_code} for {u.source_id}"
        for u in uncertainty
        if not any(u.reason_code in p.codes and u.source_id in p.source_ids for p in memo.points)
    ]
    if omitted:
        return f"the memo omits uncertainty reasons {omitted}"
    return None


def _user_prompt(
    validated: ValidatedApplication,
    enrichment: EnrichmentData,
    assessment: RiskAssessment,
    decision: str,
    reason_codes: list[str],
    uncertainty: list[UnknownInput],
) -> str:
    # One JSON object: JSON escaping keeps applicant and record text inside its own strings.
    application = validated.application
    data = {
        "decision": decision,
        "reason_codes": reason_codes,
        "business_summary": validated.business_summary,
        "application_fields": application.model_dump(mode="json", exclude={"business_description"}),
        "score_range": [assessment.score_min, assessment.score_max],
        "rule_points": {r.rule_id: [r.points_min, r.points_max] for r in assessment.rule_results},
        "knockouts": assessment.knockouts,
        "findings": [
            finding.model_dump(mode="json")
            for finding in [*validated.findings, *enrichment.findings]
        ],
        "uncertainty_reasons": [u.model_dump(mode="json") for u in uncertainty],
        "score_explanation": assessment.explanation,
        "score_explanation_source": assessment.explanation_source,
    }
    return json.dumps(data, indent=2, ensure_ascii=False)
