"""Intake agent: validates the application, then checks its description against its answers."""

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from underwriting.findings import (
    require_preconditions_implemented,
    system_prompt,
    verify_findings,
)
from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import Policy
from underwriting.schemas import (
    Application,
    IntakeReasoning,
    IntakeResult,
    ValidatedApplication,
    ValidationIssue,
)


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
    require_preconditions_implemented(stage)
    try:
        application = Application.model_validate(raw_application)
    except ValidationError as error:
        return IntakeResult(validated_application=None, validation_issues=_issues(error))

    prompt = Prompt(system=system_prompt("intake_v1", stage), user=_user_prompt(application))
    reasoning = await model.generate(IntakeReasoning, prompt, record_usage=record_usage)

    findings, discarded = verify_findings(
        reasoning.findings, stage, application, lambda _: application.business_description
    )
    validated = ValidatedApplication(
        application=application,
        business_summary=reasoning.business_summary,
        findings=findings,
        discarded_findings=discarded,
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
    fields = application.model_dump(mode="json", exclude={"business_description"})
    return (
        f"<application_fields>\n{json.dumps(fields, indent=2)}\n</application_fields>\n\n"
        f"<business_description>\n{application.business_description}\n</business_description>"
    )
