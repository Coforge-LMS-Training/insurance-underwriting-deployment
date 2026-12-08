"""AWS Lambda handler that runs the deterministic guardrail and persists decisions to DynamoDB."""

import os
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Protocol

from deploy.contracts import GuardrailInvocation
from underwriting.errors import ConfigurationError
from underwriting.guardrail import check_recommendation
from underwriting.policy import Policy, load_policy

DEFAULT_LAMBDA_POLICY_PATH = Path(__file__).resolve().parents[1] / "data" / "policy_v1.json"


class PolicyHashMismatchError(ValueError):
    """The caller's policy version or hash does not match the Lambda's trusted policy."""


class DecisionStore(Protocol):
    """Minimal persistence contract for finalized underwriting decisions."""

    def save(self, item: dict[str, Any]) -> None: ...


class DynamoDBDecisionStore:
    """Persists finalized guardrail decisions to a single DynamoDB table."""

    def __init__(self, table_name: str, *, region_name: str | None = None) -> None:
        """Bind to the configured DynamoDB table."""
        cleaned = table_name.strip()
        if not cleaned:
            raise ConfigurationError("DECISIONS_TABLE_NAME is not set")
        # Lazy import keeps local/on-prem installs free of AWS SDK dependencies.
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region_name).Table(cleaned)

    def save(self, item: dict[str, Any]) -> None:
        """Write one finalized underwriting decision item to DynamoDB."""
        self._table.put_item(Item=item)


def process_guardrail_event(
    event: Mapping[str, Any],
    *,
    policy: Policy,
    store: DecisionStore,
) -> dict[str, Any]:
    """Validate the proposal against the pinned policy, persist the decision, and return it."""
    request = GuardrailInvocation.model_validate(event)
    # Fail closed if ECS and Lambda were deployed with different policy files.
    if (request.policy_version, request.policy_hash) != (
        policy.policy_version,
        policy.content_hash,
    ):
        raise PolicyHashMismatchError(
            f"Policy mismatch for {request.case_id}: caller sent "
            f"{request.policy_version}/{request.policy_hash}, "
            f"Lambda holds {policy.policy_version}/{policy.content_hash}"
        )

    final = check_recommendation(
        request.proposed,
        validated=request.validated,
        enrichment=request.enrichment,
        assessment=request.assessment,
        policy=policy,
    )
    payload = final.model_dump(mode="json")
    store.save(
        {
            "case_id": request.case_id,
            "run_id": request.run_id,
            "decision": payload["decision"],
            "recommendation": payload["recommendation"],
            "guardrail_findings": payload["guardrail_findings"],
        }
    )
    return payload


@cache
def _cached_policy(path_str: str) -> Policy:
    """Load and cache the trusted policy file once per warm Lambda container."""
    return load_policy(Path(path_str))


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint for deterministic guardrail verification and persistence."""
    _ = context
    table_name = os.environ.get("DECISIONS_TABLE_NAME", "").strip()
    if not table_name:
        raise ConfigurationError("DECISIONS_TABLE_NAME is not set")
    policy_path = os.environ.get("UNDERWRITING_POLICY_PATH", str(DEFAULT_LAMBDA_POLICY_PATH))
    policy = _cached_policy(policy_path)
    store = DynamoDBDecisionStore(table_name, region_name=os.environ.get("AWS_REGION"))
    return process_guardrail_event(event, policy=policy, store=store)
