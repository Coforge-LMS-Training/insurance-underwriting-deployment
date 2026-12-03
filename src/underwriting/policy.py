"""Loads the underwriting policy (`data/policy_v1.json`) into typed, read-only objects.

Only the sections the agents use are typed; the loader ignores the others until an agent
needs them.
"""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from underwriting.resilience import ConfigurationError

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policy_v1.json"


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
    loss_lookback_years: int
    finding_categories: FindingCategories


def load_policy(path: Path = DEFAULT_POLICY_PATH) -> Policy:
    try:
        return Policy.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise ConfigurationError(f"Invalid policy file {path}: {error}") from error
