"""Unit tests for the AWS guardrail wire contract, Lambda handler, and Lambda client."""

import json
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError

from deploy import lambda_guardrail
from deploy.contracts import GuardrailInvocation
from deploy.guardrail_client import GuardrailInvocationError, LambdaGuardrailClient
from deploy.lambda_guardrail import PolicyHashMismatchError, handler, process_guardrail_event
from underwriting.errors import ConfigurationError
from underwriting.policy import load_policy
from underwriting.schemas import (
    FinalRecommendation,
    InformationRequest,
    Memo,
    MemoPoint,
    ProposedRecommendation,
    RecommendationInput,
)

POLICY = load_policy()
PREPARED_APP_002 = RecommendationInput.model_validate_json(
    (
        Path(__file__).resolve().parents[2] / "data" / "risk_scoring_outputs" / "APP-002.json"
    ).read_text(encoding="utf-8")
)
REASON_CODES = [
    "PRIOR_LOSSES",
    "HOOD_MAINTENANCE",
    "SOLID_FUEL_COOKING",
    "LIQUOR_SHARE",
    "PROPERTY_PROTECTION",
]
VALID_MEMO = Memo(
    summary="Wood-fired trattoria with prior duct fire and infrequent hood cleaning.",
    points=[
        MemoPoint(
            text="Prior duct fire adds 20 risk points.",
            codes=["PRIOR_LOSSES"],
            source_ids=[],
        )
    ],
)
VALID_PROPOSAL = ProposedRecommendation(
    decision="refer",
    headline="Refer: score 55; PRIOR_LOSSES, HOOD_MAINTENANCE",
    reason_codes=REASON_CODES,
    uncertainty_reasons=[],
    information_requests=[
        InformationRequest(code=code, request=POLICY.information_requests[code])
        for code in REASON_CODES
    ],
    memo=VALID_MEMO,
)
TAMPERED_APPROVE_PROPOSAL = ProposedRecommendation(
    decision="approve",
    headline="Approve: score 55; PRIOR_LOSSES",
    reason_codes=["PRIOR_LOSSES"],
    uncertainty_reasons=[],
    information_requests=[],
    memo=VALID_MEMO,
)
UNRECORDED_REASON_PROPOSAL = ProposedRecommendation(
    decision="refer",
    headline="Refer: score 55; NEW_VENTURE",
    reason_codes=["PRIOR_LOSSES", "NEW_VENTURE"],
    uncertainty_reasons=[],
    information_requests=[],
    memo=VALID_MEMO,
)


class _RecordingStore:
    """In-memory fake DynamoDB store recording every saved decision item."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def save(self, item: dict[str, Any]) -> None:
        """Record one finalized decision item."""
        self.items.append(item)


class _ExplodingStore:
    """Exploding fake proving DynamoDB is never written when validation fails."""

    def save(self, item: dict[str, Any]) -> None:
        """Fail the test if persistence is attempted."""
        raise AssertionError("DynamoDB store must not be written when validation fails")


def _invocation(
    proposed: ProposedRecommendation = VALID_PROPOSAL,
    *,
    policy_version: str = POLICY.policy_version,
    policy_hash: str = POLICY.content_hash,
) -> GuardrailInvocation:
    """Build a guardrail invocation from the prepared APP-002 fixture."""
    return GuardrailInvocation(
        case_id=PREPARED_APP_002.case_id,
        run_id="run-123",
        source_run_id=PREPARED_APP_002.source_run_id,
        policy_version=policy_version,
        policy_hash=policy_hash,
        proposed=proposed,
        validated=PREPARED_APP_002.validated_application,
        enrichment=PREPARED_APP_002.enrichment_data,
        assessment=PREPARED_APP_002.risk_assessment,
    )


def _event(
    proposed: ProposedRecommendation = VALID_PROPOSAL,
    *,
    policy_version: str = POLICY.policy_version,
    policy_hash: str = POLICY.content_hash,
) -> dict[str, Any]:
    """Serialize a guardrail invocation into a Lambda event dict."""
    return _invocation(proposed, policy_version=policy_version, policy_hash=policy_hash).model_dump(
        mode="json"
    )


async def _invoke_client(client: LambdaGuardrailClient) -> FinalRecommendation:
    """Call a LambdaGuardrailClient with the prepared APP-002 fixture."""
    return await client(
        VALID_PROPOSAL,
        case_id=PREPARED_APP_002.case_id,
        run_id="run-123",
        source_run_id=PREPARED_APP_002.source_run_id,
        validated=PREPARED_APP_002.validated_application,
        enrichment=PREPARED_APP_002.enrichment_data,
        assessment=PREPARED_APP_002.risk_assessment,
        policy=POLICY,
    )


def _ok_invoker(body: dict[str, Any], *, seen: list[tuple[str, bytes]] | None = None) -> Any:
    """Build a fake Lambda invoker returning HTTP 200 with the given JSON body."""

    def invoke(function_name: str, payload: bytes) -> dict[str, Any]:
        if seen is not None:
            seen.append((function_name, payload))
        return {"StatusCode": 200, "PayloadBytes": json.dumps(body).encode("utf-8")}

    return invoke


# ---------- GuardrailInvocation contract ----------


def test_guardrail_invocation_json_round_trip_preserves_contract():
    original = _invocation()

    rebuilt = GuardrailInvocation.model_validate_json(original.model_dump_json())

    assert rebuilt == original


def test_guardrail_invocation_blank_case_id_raises_validation_error():
    payload = _event() | {"case_id": "   "}

    with pytest.raises(ValidationError):
        GuardrailInvocation.model_validate(payload)


def test_guardrail_invocation_blank_run_id_raises_validation_error():
    payload = _event() | {"run_id": ""}

    with pytest.raises(ValidationError):
        GuardrailInvocation.model_validate(payload)


def test_guardrail_invocation_mismatched_case_id_raises_validation_error():
    payload = _event() | {"case_id": "APP-999"}

    with pytest.raises(ValidationError, match="APP-999"):
        GuardrailInvocation.model_validate(payload)


# ---------- lambda_guardrail: valid proposal ----------


def test_process_guardrail_event_valid_proposal_returns_refer_decision():
    store = _RecordingStore()

    response = process_guardrail_event(_event(), policy=POLICY, store=store)

    assert response["decision"] == "refer"


def test_process_guardrail_event_valid_proposal_returns_empty_guardrail_findings():
    store = _RecordingStore()

    response = process_guardrail_event(_event(), policy=POLICY, store=store)

    assert response["guardrail_findings"] == []


def test_process_guardrail_event_valid_proposal_returns_valid_final_recommendation():
    store = _RecordingStore()

    response = process_guardrail_event(_event(), policy=POLICY, store=store)

    assert FinalRecommendation.model_validate(response).decision == "refer"


def test_process_guardrail_event_valid_proposal_saves_exactly_one_dynamodb_item():
    store = _RecordingStore()

    process_guardrail_event(_event(), policy=POLICY, store=store)

    assert len(store.items) == 1


def test_process_guardrail_event_valid_proposal_persists_case_and_run_keys():
    store = _RecordingStore()

    process_guardrail_event(_event(), policy=POLICY, store=store)

    assert (store.items[0]["case_id"], store.items[0]["run_id"]) == ("APP-002", "run-123")


def test_process_guardrail_event_valid_proposal_persists_final_decision():
    store = _RecordingStore()

    process_guardrail_event(_event(), policy=POLICY, store=store)

    assert store.items[0]["decision"] == "refer"


# ---------- lambda_guardrail: adversarial proposals ----------


def test_process_guardrail_event_tampered_approve_proposal_forces_refer_response():
    store = _RecordingStore()

    response = process_guardrail_event(
        _event(TAMPERED_APPROVE_PROPOSAL), policy=POLICY, store=store
    )

    assert response["decision"] == "refer"


def test_process_guardrail_event_tampered_approve_proposal_records_decision_precedence_finding():
    store = _RecordingStore()

    response = process_guardrail_event(
        _event(TAMPERED_APPROVE_PROPOSAL), policy=POLICY, store=store
    )

    assert [f["check"] for f in response["guardrail_findings"]] == ["decision_precedence"]


def test_process_guardrail_event_tampered_approve_proposal_persists_forced_refer_not_approve():
    store = _RecordingStore()

    process_guardrail_event(_event(TAMPERED_APPROVE_PROPOSAL), policy=POLICY, store=store)

    assert store.items[0]["decision"] == "refer"


def test_process_guardrail_event_unrecorded_reason_code_flags_reason_codes_check():
    store = _RecordingStore()

    response = process_guardrail_event(
        _event(UNRECORDED_REASON_PROPOSAL), policy=POLICY, store=store
    )

    assert [f["check"] for f in response["guardrail_findings"]] == ["reason_codes"]


# ---------- lambda_guardrail: policy drift and invalid payloads ----------


def test_process_guardrail_event_mismatched_policy_hash_raises_policy_hash_mismatch():
    with pytest.raises(PolicyHashMismatchError):
        process_guardrail_event(
            _event(policy_hash="deadbeef"), policy=POLICY, store=_ExplodingStore()
        )


def test_process_guardrail_event_mismatched_policy_version_raises_policy_hash_mismatch():
    with pytest.raises(PolicyHashMismatchError):
        process_guardrail_event(_event(policy_version="v0"), policy=POLICY, store=_ExplodingStore())


def test_process_guardrail_event_invalid_payload_raises_validation_error_without_saving():
    with pytest.raises(ValidationError):
        process_guardrail_event({"case_id": "APP-002"}, policy=POLICY, store=_ExplodingStore())


def test_process_guardrail_event_mismatched_case_id_raises_without_saving():
    payload = _event() | {"case_id": "APP-999"}

    with pytest.raises(ValidationError):
        process_guardrail_event(payload, policy=POLICY, store=_ExplodingStore())


def test_lambda_handler_missing_table_env_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("DECISIONS_TABLE_NAME", raising=False)

    with pytest.raises(ConfigurationError, match="DECISIONS_TABLE_NAME"):
        handler(_event(), None)


# ---------- lambda_guardrail: structured logs ----------


class _Lines:
    """Captures what the Lambda logs, one dict per JSON line."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __call__(self, event: str, **fields: Any) -> None:
        # Round-trip through JSON, as CloudWatch would see the line.
        self.records.append(json.loads(json.dumps({"event": event, **fields}, default=str)))

    def events(self) -> list[str]:
        return [r["event"] for r in self.records]

    def first(self, event: str) -> dict[str, Any]:
        return next(r for r in self.records if r["event"] == event)


class _DeniedStore:
    """Fake DynamoDB table that refuses the write as an IAM-denied PutItem would."""

    table_name = "decisions"

    def save(self, item: dict[str, Any]) -> None:
        raise ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "PutItem"
        )


class _Context:
    """The parts of the Lambda context object the handler reads."""

    aws_request_id = "req-1"
    function_version = "$LATEST"

    def get_remaining_time_in_millis(self) -> int:
        return 14_000


def _logged(event: dict[str, Any], store: Any = None) -> _Lines:
    lines = _Lines()
    process_guardrail_event(event, policy=POLICY, store=store or _RecordingStore(), log=lines)
    return lines


def _logged_failure(event: dict[str, Any], store: Any = None) -> _Lines:
    lines = _Lines()
    with pytest.raises((ValidationError, PolicyHashMismatchError, ClientError)):
        process_guardrail_event(event, policy=POLICY, store=store or _ExplodingStore(), log=lines)
    return lines


def _handler_lines(capsys) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]


def test_lambda_log_valid_proposal_traces_each_step_in_order():
    assert _logged(_event()).events() == [
        "request_validated",
        "guardrail_checked",
        "decision_saved",
    ]


def test_lambda_log_valid_proposal_names_case_and_run_on_every_line():
    records = _logged(_event()).records

    assert {(r["case_id"], r["run_id"]) for r in records} == {("APP-002", "run-123")}


def test_lambda_log_request_validated_states_the_proposal_and_score():
    line = _logged(_event()).first("request_validated")

    assert (line["proposed_decision"], line["reason_codes"], line["memo_points"]) == (
        "refer",
        REASON_CODES,
        1,
    )


def test_lambda_log_kept_proposal_is_not_overridden():
    line = _logged(_event()).first("guardrail_checked")

    assert (line["final_decision"], line["overridden"], line["findings"]) == ("refer", False, [])


def test_lambda_log_tampered_approve_is_overridden_with_its_finding():
    line = _logged(_event(TAMPERED_APPROVE_PROPOSAL)).first("guardrail_checked")

    assert (line["proposed_decision"], line["final_decision"], line["overridden"]) == (
        "approve",
        "refer",
        True,
    )
    assert [f["check"] for f in line["findings"]] == ["decision_precedence"]


def test_lambda_log_valid_proposal_contains_no_applicant_or_memo_text():
    application = PREPARED_APP_002.validated_application.application
    text = json.dumps(_logged(_event()).records)

    for secret in (
        application.business_name,
        application.business_description,
        VALID_MEMO.summary,
        VALID_MEMO.points[0].text,
    ):
        assert secret not in text


def test_lambda_log_invalid_payload_lists_error_locations():
    line = _logged_failure(_event() | {"proposed": "SENTINEL applicant text"}).first("rejected")

    assert (line["stage"], line["case_id"], line["errors"][0]["loc"]) == (
        "validation",
        "APP-002",
        ["proposed"],
    )


def test_lambda_log_invalid_payload_leaves_out_the_input_values():
    lines = _logged_failure(_event() | {"proposed": "SENTINEL applicant text"})

    assert "SENTINEL" not in json.dumps(lines.records)


def test_lambda_log_policy_mismatch_states_both_policies():
    line = _logged_failure(_event(policy_hash="deadbeef")).first("rejected")

    assert (line["stage"], line["caller_policy"]["hash"], line["lambda_policy"]["hash"]) == (
        "policy_check",
        "deadbeef",
        POLICY.content_hash,
    )


def test_lambda_log_denied_write_states_the_aws_error_code():
    line = _logged_failure(_event(), _DeniedStore()).first("rejected")

    assert (line["stage"], line["error_type"], line["error_code"]) == (
        "persist",
        "ClientError",
        "AccessDeniedException",
    )


def test_lambda_log_denied_write_logs_no_saved_decision():
    assert "decision_saved" not in _logged_failure(_event(), _DeniedStore()).events()


def test_lambda_log_decision_saved_names_the_table():
    store = _RecordingStore()
    store.table_name = "decisions"  # type: ignore[attr-defined]

    assert _logged(_event(), store).first("decision_saved")["table"] == "decisions"


def test_lambda_handler_logs_start_and_finish_with_request_id(monkeypatch, capsys):
    monkeypatch.setenv("DECISIONS_TABLE_NAME", "decisions")
    monkeypatch.setattr(
        lambda_guardrail, "DynamoDBDecisionStore", lambda *a, **k: _RecordingStore()
    )

    handler(_event(), _Context())

    lines = [r for r in _handler_lines(capsys) if r["event"] != "policy_loaded"]
    assert [r["event"] for r in lines] == [
        "invocation_started",
        "request_validated",
        "guardrail_checked",
        "decision_saved",
        "invocation_finished",
    ]
    assert {r["request_id"] for r in lines} == {"req-1"}
    assert (lines[-1]["outcome"], lines[-1]["final_decision"]) == ("persisted", "refer")


def test_lambda_handler_marks_only_the_first_invocation_as_a_cold_start(monkeypatch, capsys):
    monkeypatch.setenv("DECISIONS_TABLE_NAME", "decisions")
    monkeypatch.setattr(
        lambda_guardrail, "DynamoDBDecisionStore", lambda *a, **k: _RecordingStore()
    )
    monkeypatch.setattr(lambda_guardrail, "_COLD_START", True)

    handler(_event(), _Context())
    handler(_event(), _Context())

    started = [r for r in _handler_lines(capsys) if r["event"] == "invocation_started"]
    assert [r["cold_start"] for r in started] == [True, False]


def test_lambda_handler_missing_table_env_logs_config_rejection_and_error_outcome(
    monkeypatch, capsys
):
    monkeypatch.delenv("DECISIONS_TABLE_NAME", raising=False)

    with pytest.raises(ConfigurationError):
        handler(_event(), _Context())

    lines = _handler_lines(capsys)
    assert (lines[-2]["event"], lines[-2]["stage"]) == ("rejected", "config")
    assert (lines[-1]["event"], lines[-1]["outcome"]) == ("invocation_finished", "error")


# ---------- LambdaGuardrailClient ----------


def test_lambda_guardrail_client_blank_function_name_raises_configuration_error():
    with pytest.raises(ConfigurationError, match="GUARDRAIL_LAMBDA_NAME"):
        LambdaGuardrailClient("   ", invoker=_ok_invoker({}))


async def test_lambda_guardrail_client_invokes_configured_function_name():
    seen: list[tuple[str, bytes]] = []
    expected = FinalRecommendation(
        decision="refer", recommendation=VALID_PROPOSAL, guardrail_findings=[]
    )
    client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_ok_invoker(expected.model_dump(mode="json"), seen=seen)
    )

    await _invoke_client(client)

    assert seen[0][0] == "underwriting-guardrail"


async def test_lambda_guardrail_client_sends_policy_hash_in_payload():
    seen: list[tuple[str, bytes]] = []
    expected = FinalRecommendation(
        decision="refer", recommendation=VALID_PROPOSAL, guardrail_findings=[]
    )
    client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_ok_invoker(expected.model_dump(mode="json"), seen=seen)
    )

    await _invoke_client(client)

    assert json.loads(seen[0][1])["policy_hash"] == POLICY.content_hash


async def test_lambda_guardrail_client_valid_response_returns_final_recommendation():
    expected = FinalRecommendation(
        decision="refer", recommendation=VALID_PROPOSAL, guardrail_findings=[]
    )
    client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_ok_invoker(expected.model_dump(mode="json"))
    )

    actual = await _invoke_client(client)

    assert actual == expected


async def test_lambda_guardrail_client_function_error_raises_guardrail_invocation_error():
    def failing_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
        return {
            "StatusCode": 200,
            "FunctionError": "Unhandled",
            "PayloadBytes": b'{"errorMessage": "PolicyHashMismatchError"}',
        }

    client = LambdaGuardrailClient("underwriting-guardrail", invoker=failing_invoker)

    with pytest.raises(GuardrailInvocationError, match="Unhandled"):
        await _invoke_client(client)


@pytest.mark.parametrize("status_code", [202, 400, 500], ids=["202_async", "400_bad", "500_err"])
async def test_lambda_guardrail_client_non_200_status_raises_guardrail_invocation_error(
    status_code,
):
    def bad_status_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
        return {"StatusCode": status_code, "PayloadBytes": b"{}"}

    client = LambdaGuardrailClient("underwriting-guardrail", invoker=bad_status_invoker)

    with pytest.raises(GuardrailInvocationError, match=str(status_code)):
        await _invoke_client(client)


async def test_lambda_guardrail_client_malformed_json_raises_guardrail_invocation_error():
    def malformed_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
        return {"StatusCode": 200, "PayloadBytes": b"not-json"}

    client = LambdaGuardrailClient("underwriting-guardrail", invoker=malformed_invoker)

    with pytest.raises(GuardrailInvocationError):
        await _invoke_client(client)


async def test_lambda_guardrail_client_invoker_exception_raises_guardrail_invocation_error():
    def exploding_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
        raise RuntimeError("socket timeout")

    client = LambdaGuardrailClient("underwriting-guardrail", invoker=exploding_invoker)

    with pytest.raises(GuardrailInvocationError, match="socket timeout"):
        await _invoke_client(client)
