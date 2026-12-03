"""Intake agent: validates the application, then checks its description against its answers."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from string import Template
from typing import Any

from pydantic import ValidationError

from underwriting.models import ModelAdapter, Prompt, UsageSink
from underwriting.policy import FindingCategory, FindingStage, Policy
from underwriting.resilience import ConfigurationError
from underwriting.schemas import (
    Application,
    DiscardedFinding,
    Finding,
    IntakeReasoning,
    IntakeResult,
    ValidatedApplication,
    ValidationIssue,
)

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "intake_v1.md"

# Code for each precondition in the policy, keyed by its exact text, so a policy edit the
# code doesn't implement fails fast instead of being skipped.
PRECONDITIONS: dict[str, Callable[[Application, Finding], bool]] = {
    "application[field] != implied_value": (
        lambda application, finding: (
            getattr(application, str(finding.field)) != finding.implied_value
        )
    ),
    "application.alcohol_sales_pct == 0": (
        lambda application, _: application.alcohol_sales_pct == 0
    ),
}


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
    _require_preconditions_implemented(stage)
    try:
        application = Application.model_validate(raw_application)
    except ValidationError as error:
        return IntakeResult(validated_application=None, validation_issues=_issues(error))

    reasoning = await model.generate(
        IntakeReasoning, _prompt(application, stage), record_usage=record_usage
    )

    categories = {category.id: category for category in stage.categories}
    findings, discarded = [], []
    for finding in reasoning.findings:
        reason = _discard_reason(finding, application, categories)
        if reason is None:
            findings.append(finding)
        else:
            discarded.append(DiscardedFinding(finding=finding, reason=reason))
    validated = ValidatedApplication(
        application=application,
        business_summary=reasoning.business_summary,
        findings=findings,
        discarded_findings=discarded,
        referral_triggers=[stage.raises] if findings else [],
    )
    return IntakeResult(validated_application=validated, validation_issues=[])


def _require_preconditions_implemented(stage: FindingStage) -> None:
    for category in stage.categories:
        if category.precondition and category.precondition not in PRECONDITIONS:
            raise ConfigurationError(
                f"Policy precondition {category.precondition!r} of {category.id} has no code"
            )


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


def _prompt(application: Application, stage: FindingStage) -> Prompt:
    categories = "\n".join(_describe(category) for category in stage.categories)
    system = Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(categories=categories)
    fields = application.model_dump(mode="json", exclude={"business_description"})
    user = (
        f"<application_fields>\n{json.dumps(fields, indent=2)}\n</application_fields>\n\n"
        f"<business_description>\n{application.business_description}\n</business_description>"
    )
    return Prompt(system=system, user=user)


def _describe(category: FindingCategory) -> str:
    lines = [f"- {category.id}: {category.description}", f"  Report: {', '.join(category.fields)}"]
    if category.allowed_fields:
        lines.append(f"  field is one of: {', '.join(category.allowed_fields)}")
    if category.precondition:
        lines.append(f"  Only when: {category.precondition}")
    return "\n".join(lines)


def _discard_reason(
    finding: Finding, application: Application, categories: dict[str, FindingCategory]
) -> str | None:
    """The first of the policy's four verification checks the finding fails, or None."""
    category = categories.get(finding.category)
    if category is None:
        return f"{finding.category!r} is not an intake finding category"
    if "field" in category.fields and finding.field not in category.allowed_fields:
        return f"field {finding.field!r} is not one of {category.allowed_fields}"
    if "implied_value" in category.fields and finding.implied_value is None:
        return "implied_value is missing"
    if not finding.quote.strip() or finding.quote not in application.business_description:
        return "the quote is not verbatim in business_description"
    if category.precondition and not PRECONDITIONS[category.precondition](application, finding):
        return f"the precondition {category.precondition!r} does not hold"
    return None
