"""Enrichment agent: looks up the business's records and checks its claims against the form."""

import json
from datetime import date

from underwriting.findings import (
    require_preconditions_implemented,
    system_prompt,
    verify_findings,
)
from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import Policy
from underwriting.providers import RecordsProvider
from underwriting.schemas import Application, Claim, EnrichmentData, EnrichmentReasoning


async def enrichment_agent(
    application: Application,
    *,
    policy: Policy,
    records: RecordsProvider,
    model: ModelAdapter,
    record_usage: UsageSink,
) -> EnrichmentData:
    """Look up both required sources, count the claims, and verify the model's findings.

    A required source with no record is returned in `missing_sources` without calling the
    model. The model reads only claims inside the lookback period, and isn't called when
    there are none. Model errors propagate, so the pipeline can retry or escalate them.
    """
    stage = policy.finding_categories.enrichment
    require_preconditions_implemented(stage)
    property_record = records.find_property_record(application.business_id)
    claims_history = records.find_claims_history(application.business_id)
    found = {"property_records": property_record, "claims_history": claims_history}
    required = policy.required_inputs.required_sources
    missing = [source for source in required if found[source] is None]
    # claims_history is None only when it is missing; the check also narrows its type.
    if missing or claims_history is None:
        return EnrichmentData(
            property_record=property_record,
            claims_history=claims_history,
            missing_sources=missing,
            claims_in_lookback=[],
            undeclared_claims=0,
            findings=[],
            discarded_findings=[],
            referral_triggers=[],
        )

    start = _lookback_start(application.submitted_on, policy.loss_lookback_years)
    claims = [claim for claim in claims_history.claims if claim.date_of_loss >= start]
    undeclared = max(0, len(claims) - application.prior_claims_last_3_years)

    findings, discarded = [], []
    if claims:
        prompt = Prompt(
            system=system_prompt("enrichment_v1", stage), user=_user_prompt(application, claims)
        )
        reasoning = await model.generate(EnrichmentReasoning, prompt, record_usage=record_usage)
        descriptions = {claim.claim_id: claim.description for claim in claims}
        findings, discarded = verify_findings(
            reasoning.findings,
            stage,
            application,
            lambda finding: descriptions.get(finding.claim_id) if finding.claim_id else None,
        )

    return EnrichmentData(
        property_record=property_record,
        claims_history=claims_history,
        missing_sources=[],
        claims_in_lookback=claims,
        undeclared_claims=undeclared,
        findings=findings,
        discarded_findings=discarded,
        referral_triggers=[stage.raises] if findings or undeclared else [],
    )


def _lookback_start(submitted_on: date, years: int) -> date:
    """The first day of the lookback period, which ends on the submission date."""
    try:
        return submitted_on.replace(year=submitted_on.year - years)
    except ValueError:
        # Submitted on Feb 29 and the start year isn't a leap year.
        return submitted_on.replace(year=submitted_on.year - years, day=28)


def _user_prompt(application: Application, claims: list[Claim]) -> str:
    fields = application.model_dump(mode="json", exclude={"business_description"})
    blocks = "\n".join(
        f'<claim id="{claim.claim_id}">\n{claim.description}\n</claim>' for claim in claims
    )
    return (
        f"<application_fields>\n{json.dumps(fields, indent=2)}\n</application_fields>\n\n"
        f"<claims>\n{blocks}\n</claims>"
    )
