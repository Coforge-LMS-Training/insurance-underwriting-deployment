"""Typed wire contract shared by the ECS recommendation runner and Guardrail Lambda."""

from pydantic import BaseModel, ConfigDict

from underwriting.schemas import (
    EnrichmentData,
    ProposedRecommendation,
    RiskAssessment,
    Text,
    ValidatedApplication,
)


class GuardrailInvocation(BaseModel):
    """Payload sent from the ECS recommendation task to the Guardrail Lambda."""

    # Strict validation prevents silent type coercion across the network boundary.
    model_config = ConfigDict(frozen=True, strict=True)

    case_id: Text
    run_id: Text
    source_run_id: str | None = None
    policy_version: Text
    policy_hash: Text
    proposed: ProposedRecommendation
    validated: ValidatedApplication
    enrichment: EnrichmentData
    assessment: RiskAssessment
