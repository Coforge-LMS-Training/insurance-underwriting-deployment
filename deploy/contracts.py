"""Typed wire contract shared by the ECS recommendation runner and Guardrail Lambda."""

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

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

    @model_validator(mode="after")
    def _case_id_matches_application(self) -> Self:
        """Ensure the envelope case_id matches the validated application before persistence."""
        app_case_id = self.validated.application.case_id
        if self.case_id != app_case_id:
            raise ValueError(
                f"case_id {self.case_id!r} does not match application case_id {app_case_id!r}"
            )
        return self
