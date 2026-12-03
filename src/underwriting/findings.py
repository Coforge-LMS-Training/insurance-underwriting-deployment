"""Closed finding categories, shared by intake and enrichment (DOMAIN.md Section 4).

The LLM reports findings; code here verifies each one with the policy's four checks
(category, fields, quote, precondition). Agents can't import each other, so the shared
steps live here.
"""

from collections.abc import Callable
from pathlib import Path
from string import Template

from underwriting.policy import FindingCategory, FindingStage
from underwriting.resilience import ConfigurationError
from underwriting.schemas import Application, DiscardedFinding, Finding

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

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
    "application.fire_suppression_present == true": (
        lambda application, _: application.fire_suppression_present
    ),
}


def require_preconditions_implemented(stage: FindingStage) -> None:
    for category in stage.categories:
        if category.precondition and category.precondition not in PRECONDITIONS:
            raise ConfigurationError(
                f"Policy precondition {category.precondition!r} of {category.id} has no code"
            )


def system_prompt(name: str, stage: FindingStage) -> str:
    """The prompt file `name`, with the stage's categories written in."""
    template = Template((PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8"))
    return template.substitute(categories="\n".join(map(_describe, stage.categories)))


def verify_findings[F: Finding](
    findings: list[F],
    stage: FindingStage,
    application: Application,
    source_text: Callable[[F], str | None],
) -> tuple[list[F], list[DiscardedFinding]]:
    """Split findings into verified and discarded.

    `source_text` gives the text a finding must quote, or None when the finding names a
    source that doesn't exist (an unknown claim_id).
    """
    categories = {category.id: category for category in stage.categories}
    verified, discarded = [], []
    for finding in findings:
        reason = _discard_reason(finding, categories, application, stage, source_text)
        if reason is None:
            verified.append(finding)
        else:
            discarded.append(DiscardedFinding(finding=finding, reason=reason))
    return verified, discarded


def _discard_reason[F: Finding](
    finding: F,
    categories: dict[str, FindingCategory],
    application: Application,
    stage: FindingStage,
    source_text: Callable[[F], str | None],
) -> str | None:
    """The first of the four checks the finding fails, or None."""
    category = categories.get(finding.category)
    if category is None:
        return f"{finding.category!r} is not a finding category of this stage"
    if "field" in category.fields and finding.field not in category.allowed_fields:
        return f"field {finding.field!r} is not one of {category.allowed_fields}"
    if "implied_value" in category.fields and finding.implied_value is None:
        return "implied_value is missing"
    text = source_text(finding)
    if text is None:
        return f"no {stage.source_text} found"
    if not finding.quote.strip() or finding.quote not in text:
        return f"the quote is not verbatim in the {stage.source_text}"
    if category.precondition and not PRECONDITIONS[category.precondition](application, finding):
        return f"the precondition {category.precondition!r} does not hold"
    return None


def _describe(category: FindingCategory) -> str:
    lines = [f"- {category.id}: {category.description}", f"  Report: {', '.join(category.fields)}"]
    if category.allowed_fields:
        lines.append(f"  field is one of: {', '.join(category.allowed_fields)}")
    if category.precondition:
        lines.append(f"  Only when: {category.precondition}")
    return "\n".join(lines)
