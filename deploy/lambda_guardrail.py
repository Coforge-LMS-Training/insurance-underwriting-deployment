"""AWS Lambda handler that runs the deterministic guardrail and persists decisions to DynamoDB.

Each step writes one JSON line to CloudWatch: IDs, codes, decisions and timings only, never
applicant text or the memo.
"""

import json
import os
import time
from collections.abc import Callable, Mapping
from functools import cache, partial
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from deploy.contracts import GuardrailInvocation
from underwriting.errors import ConfigurationError
from underwriting.guardrail import check_recommendation
from underwriting.policy import Policy, load_policy

DEFAULT_LAMBDA_POLICY_PATH = Path(__file__).resolve().parents[1] / "data" / "policy_v1.json"

LogFn = Callable[..., None]

# True until the first invocation in this container finishes starting.
_COLD_START = True


def _log(event: str, **fields: Any) -> None:
    # Flushed at once: a timed-out invocation still leaves every line it wrote.
    print(json.dumps({"event": event, **fields}, default=str), flush=True)


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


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

        self.table_name = cleaned
        self._table = boto3.resource("dynamodb", region_name=region_name).Table(cleaned)

    def save(self, item: dict[str, Any]) -> None:
        """Write one finalized underwriting decision item to DynamoDB."""
        self._table.put_item(Item=item)


def _aws_error_code(error: BaseException) -> str | None:
    """The AWS error code of a botocore ClientError, such as AccessDeniedException."""
    response = getattr(error, "response", None)
    if isinstance(response, Mapping):
        return response.get("Error", {}).get("Code")
    return None


def process_guardrail_event(
    event: Mapping[str, Any],
    *,
    policy: Policy,
    store: DecisionStore,
    log: LogFn = _log,
) -> dict[str, Any]:
    """Validate the proposal against the pinned policy, persist the decision, and return it."""
    try:
        request = GuardrailInvocation.model_validate(event)
    except ValidationError as error:
        # Locations and messages only: include_input=False keeps applicant values out.
        errors = [
            {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
            for e in error.errors(include_input=False, include_url=False)
        ]
        log(
            "rejected",
            stage="validation",
            case_id=event.get("case_id") if isinstance(event.get("case_id"), str) else None,
            error_type=type(error).__name__,
            error_count=error.error_count(),
            errors=errors,
        )
        raise

    proposed, assessment = request.proposed, request.assessment
    ids = {"case_id": request.case_id, "run_id": request.run_id}
    log(
        "request_validated",
        **ids,
        source_run_id=request.source_run_id,
        proposed_decision=proposed.decision,
        reason_codes=proposed.reason_codes,
        score_min=assessment.score_min,
        score_max=assessment.score_max,
        knockouts=assessment.knockouts,
        referral_triggers=[
            *request.validated.referral_triggers,
            *request.enrichment.referral_triggers,
        ],
        memo_points=len(proposed.memo.points),
        policy_version=request.policy_version,
        policy_hash=request.policy_hash,
    )

    # Fail closed if ECS and Lambda were deployed with different policy files.
    if (request.policy_version, request.policy_hash) != (
        policy.policy_version,
        policy.content_hash,
    ):
        error = PolicyHashMismatchError(
            f"Policy mismatch for {request.case_id}: caller sent "
            f"{request.policy_version}/{request.policy_hash}, "
            f"Lambda holds {policy.policy_version}/{policy.content_hash}"
        )
        log(
            "rejected",
            stage="policy_check",
            **ids,
            error_type=type(error).__name__,
            error=str(error),
            caller_policy={"version": request.policy_version, "hash": request.policy_hash},
            lambda_policy={"version": policy.policy_version, "hash": policy.content_hash},
        )
        raise error

    started = time.perf_counter()
    final = check_recommendation(
        proposed,
        validated=request.validated,
        enrichment=request.enrichment,
        assessment=assessment,
        policy=policy,
    )
    log(
        "guardrail_checked",
        **ids,
        proposed_decision=proposed.decision,
        final_decision=final.decision,
        overridden=final.decision != proposed.decision,
        findings=[{"check": f.check, "detail": f.detail} for f in final.guardrail_findings],
        duration_ms=_ms_since(started),
    )

    payload = final.model_dump(mode="json")
    started = time.perf_counter()
    try:
        store.save(
            {
                "case_id": request.case_id,
                "run_id": request.run_id,
                "decision": payload["decision"],
                "recommendation": payload["recommendation"],
                "guardrail_findings": payload["guardrail_findings"],
            }
        )
    except Exception as error:
        log(
            "rejected",
            stage="persist",
            **ids,
            error_type=type(error).__name__,
            error_code=_aws_error_code(error),
            error=str(error),
            duration_ms=_ms_since(started),
        )
        raise
    log(
        "decision_saved",
        **ids,
        table=getattr(store, "table_name", None),
        duration_ms=_ms_since(started),
    )
    return payload


@cache
def _cached_policy(path_str: str) -> Policy:
    """Load and cache the trusted policy file once per warm Lambda container."""
    started = time.perf_counter()
    policy = load_policy(Path(path_str))
    _log(
        "policy_loaded",
        policy_version=policy.policy_version,
        policy_hash=policy.content_hash,
        path=path_str,
        duration_ms=_ms_since(started),
    )
    return policy


def _remaining_ms(context: Any) -> int | None:
    get_remaining = getattr(context, "get_remaining_time_in_millis", None)
    return get_remaining() if callable(get_remaining) else None


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint for deterministic guardrail verification and persistence."""
    global _COLD_START
    started = time.perf_counter()
    log = partial(_log, request_id=getattr(context, "aws_request_id", None))
    case_id = event.get("case_id") if isinstance(event, Mapping) else None
    log(
        "invocation_started",
        case_id=case_id,
        cold_start=_COLD_START,
        function_version=getattr(context, "function_version", None),
        remaining_ms=_remaining_ms(context),
        payload_bytes=len(json.dumps(event, default=str)),
    )
    _COLD_START = False

    try:
        table_name = os.environ.get("DECISIONS_TABLE_NAME", "").strip()
        if not table_name:
            error = ConfigurationError("DECISIONS_TABLE_NAME is not set")
            log("rejected", stage="config", error_type=type(error).__name__, error=str(error))
            raise error
        policy_path = os.environ.get("UNDERWRITING_POLICY_PATH", str(DEFAULT_LAMBDA_POLICY_PATH))
        policy = _cached_policy(policy_path)
        store = DynamoDBDecisionStore(table_name, region_name=os.environ.get("AWS_REGION"))
        payload = process_guardrail_event(event, policy=policy, store=store, log=log)
    except Exception as error:
        log(
            "invocation_finished",
            outcome="error",
            case_id=case_id,
            error_type=type(error).__name__,
            duration_ms=_ms_since(started),
            remaining_ms=_remaining_ms(context),
        )
        raise
    log(
        "invocation_finished",
        outcome="persisted",
        case_id=case_id,
        final_decision=payload["decision"],
        duration_ms=_ms_since(started),
        remaining_ms=_remaining_ms(context),
    )
    return payload
