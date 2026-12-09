"""Synchronous AWS Lambda client implementing the graph's GuardrailCheck contract."""

import asyncio
from typing import Any, Protocol

from pydantic import ValidationError

from deploy.contracts import GuardrailInvocation
from underwriting.errors import ConfigurationError
from underwriting.policy import Policy
from underwriting.schemas import (
    EnrichmentData,
    FinalRecommendation,
    ProposedRecommendation,
    RiskAssessment,
    ValidatedApplication,
)


class GuardrailInvocationError(Exception):
    """The remote Guardrail Lambda failed or returned an unusable response."""


class GuardrailCheck(Protocol):
    """Checks a proposed recommendation and returns the finalized decision."""

    async def __call__(
        self,
        proposed: ProposedRecommendation,
        *,
        case_id: str,
        run_id: str,
        source_run_id: str | None,
        validated: ValidatedApplication,
        enrichment: EnrichmentData,
        assessment: RiskAssessment,
        policy: Policy,
    ) -> FinalRecommendation: ...


class LambdaInvoker(Protocol):
    """Minimal sync invocation interface so tests can inject deterministic fakes."""

    def __call__(self, function_name: str, payload: bytes) -> dict[str, Any]: ...


def boto3_lambda_invoker(region_name: str | None = None) -> LambdaInvoker:
    """Create a synchronous AWS Lambda invoker backed by boto3."""
    # Lazy import keeps local/on-prem installs free of AWS SDK dependencies.
    import boto3

    client = boto3.client("lambda", region_name=region_name)

    def invoke(function_name: str, payload: bytes) -> dict[str, Any]:
        """Invoke the target Lambda synchronously and read its response payload."""
        response = client.invoke(
            FunctionName=function_name,
            InvocationType="RequestResponse",
            Payload=payload,
        )
        return {
            "StatusCode": response.get("StatusCode"),
            "FunctionError": response.get("FunctionError"),
            "PayloadBytes": response["Payload"].read(),
        }

    return invoke


class LambdaGuardrailClient:
    """Delegates guardrail validation and DynamoDB persistence to the Guardrail Lambda."""

    def __init__(
        self,
        function_name: str,
        *,
        invoker: LambdaInvoker | None = None,
        region_name: str | None = None,
    ) -> None:
        """Configure the target Lambda function name and invocation transport."""
        cleaned = function_name.strip()
        if not cleaned:
            raise ConfigurationError("GUARDRAIL_LAMBDA_NAME must be non-empty")
        self._function_name = cleaned
        self._invoker = invoker or boto3_lambda_invoker(region_name=region_name)

    async def __call__(
        self,
        proposed: ProposedRecommendation,
        *,
        case_id: str,
        run_id: str,
        source_run_id: str | None,
        validated: ValidatedApplication,
        enrichment: EnrichmentData,
        assessment: RiskAssessment,
        policy: Policy,
    ) -> FinalRecommendation:
        """Invoke the Guardrail Lambda synchronously and fail closed on any error."""
        request = GuardrailInvocation(
            case_id=case_id,
            run_id=run_id,
            source_run_id=source_run_id,
            policy_version=policy.policy_version,
            policy_hash=policy.content_hash,
            proposed=proposed,
            validated=validated,
            enrichment=enrichment,
            assessment=assessment,
        )
        payload = request.model_dump_json().encode("utf-8")
        try:
            # Run blocking boto3 network I/O off the asyncio event loop.
            response = await asyncio.to_thread(self._invoker, self._function_name, payload)
        except Exception as error:
            raise GuardrailInvocationError(f"Guardrail Lambda call failed: {error}") from error

        status_code = response.get("StatusCode")
        if status_code != 200:
            raise GuardrailInvocationError(f"Guardrail Lambda returned HTTP {status_code}")

        function_error = response.get("FunctionError")
        if function_error:
            detail = _decode_payload(response.get("PayloadBytes", b""))
            raise GuardrailInvocationError(f"Guardrail Lambda error ({function_error}): {detail}")

        raw_body = response.get("PayloadBytes", b"")
        try:
            return FinalRecommendation.model_validate_json(raw_body)
        except (ValidationError, ValueError) as error:
            raise GuardrailInvocationError(
                f"Guardrail Lambda returned invalid FinalRecommendation: {error}"
            ) from error


def _decode_payload(raw: bytes | str) -> str:
    """Decode raw Lambda error bytes safely for diagnostics."""
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
