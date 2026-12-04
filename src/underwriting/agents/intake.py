"""Intake agent: validates the application, then checks its description against its answers."""

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from underwriting.findings import system_prompt, verify_findings
from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import Policy
from underwriting.schemas import (
    Application,
    DiscardedFinding,
    IntakeReasoning,
    IntakeResult,
    ValidatedApplication,
    ValidationIssue,
)

PROMPT_VERSION = "intake_v1"


async def intake_agent(
    raw_application: Mapping[str, Any],
    *,
    policy: Policy,
    model: ModelAdapter,
    record_usage: UsageSink,
) -> IntakeResult:
    """Validate the application; if it is complete, ask the model for a summary and findings.

    A missing or invalid field is a blocking issue: it is returned as data and the model is
    not called. Model errors propagate, so the pipeline can retry or escalate them.
    """
    stage = policy.finding_categories.intake
    try:
        application = Application.model_validate(raw_application)
    except ValidationError as error:
        return IntakeResult(validated_application=None, validation_issues=_issues(error))

    prompt = Prompt(system=system_prompt(PROMPT_VERSION, stage), user=_user_prompt(application))
    reasoning = await model.generate(IntakeReasoning, prompt, record_usage=record_usage)

    findings, discarded = verify_findings(
        reasoning.findings, stage, application, lambda _: application.business_description
    )
    validated = ValidatedApplication(
        application=application,
        business_summary=reasoning.business_summary,
        findings=findings,
        discarded_findings=[
            DiscardedFinding(finding=finding, reason=reason) for finding, reason in discarded
        ],
        referral_triggers=[stage.raises] if findings else [],
    )
    return IntakeResult(validated_application=validated, validation_issues=[])


def _issues(error: ValidationError) -> list[ValidationIssue]:
    return [
        ValidationIssue(
            field=".".join(str(part) for part in detail["loc"]) or "application",
            # A null answer is as missing as an absent one.
            problem="missing"
            if detail["type"] == "missing" or detail["input"] is None
            else "invalid",
            detail=detail["msg"],
        )
        for detail in error.errors()
    ]


def _user_prompt(application: Application) -> str:
    # One JSON object: JSON escaping keeps the applicant's text inside its own string, so
    # text that imitates a delimiter can't change where the data starts or ends.
    fields = application.model_dump(mode="json", exclude={"business_description"})
    data = {"application_fields": fields, "business_description": application.business_description}
    return json.dumps(data, indent=2, ensure_ascii=False)
