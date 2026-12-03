"""Loads the underwriting policy (`data/policy_v1.json`) into typed, read-only objects.

Only the sections the agents use are typed; the loader ignores the others until an agent
needs them. Loading also checks that the code supports everything the policy asks for, so
an unsupported policy fails before any case is processed.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from underwriting.resilience import ConfigurationError
from underwriting.schemas import Application, Finding

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policy_v1.json"

# The record sources the code looks up (providers.RecordsProvider). Both are required:
# risk scoring needs the property record and the claims history.
SUPPORTED_SOURCES = ("property_records", "claims_history")
FIELD_COMPARISON = "application[field] != implied_value"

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


class Policy(_PolicyModel):
    policy_id: str
    policy_version: str
    required_inputs: RequiredInputs
    loss_lookback_years: int = Field(gt=0)
    finding_categories: FindingCategories

    @model_validator(mode="after")
    def _supported_by_code(self) -> Self:
        if self.required_inputs.application_required_fields != list(Application.model_fields):
            raise ValueError("application_required_fields differ from the Application form")
        if sorted(self.required_inputs.required_sources) != sorted(SUPPORTED_SOURCES):
            raise ValueError(f"required_sources must be exactly {list(SUPPORTED_SOURCES)}")
        stages = (self.finding_categories.intake, self.finding_categories.enrichment)
        for category in (category for stage in stages for category in stage.categories):
            _check_category(category)
        return self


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
        return Policy.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise ConfigurationError(f"Invalid policy file {path}: {error}") from error
