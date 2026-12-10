"""Integration tests for the ECS recommendation runner with remote Guardrail Lambda."""

import json
from pathlib import Path
from typing import Any

import pytest

from deploy.ecs_runner import main, run_cases
from deploy.guardrail_client import GuardrailInvocationError, LambdaGuardrailClient
from deploy.lambda_guardrail import process_guardrail_event
from tests.integration.cases import FAST_RETRY, MEMO_NAMES_A_DECISION, MEMO_OK, POLICY, model
from underwriting.config import Settings
from underwriting.deploy import USAGE_ERROR
from underwriting.policy import ESC_STAGE_FAILURE

PREPARED_INPUTS = Path(__file__).resolve().parents[2] / "data" / "risk_scoring_outputs"
FOUNDRY_ONLY_ENV = {
    "ANTHROPIC_FOUNDRY_API_KEY": "test-key",
    "ANTHROPIC_FOUNDRY_BASE_URL": "https://foundry-apps-01.services.ai.azure.com/anthropic/",
    "UNDERWRITING_MODEL": "claude-sonnet-5-5",
    "UNDERWRITING_USE_FALLBACK": "false",
}
ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_RESOURCE",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "OPENAI_API_KEY",
    "UNDERWRITING_FALLBACK_PROVIDER",
    "BEDROCK_MODEL",
    "UNDERWRITING_MODEL",
    "UNDERWRITING_USE_FALLBACK",
    "GUARDRAIL_LAMBDA_NAME",
    "AWS_REGION",
]


class _FakeDynamoStore:
    """In-memory fake DynamoDB table for end-to-end ECS-to-Lambda tests."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def save(self, item: dict[str, Any]) -> None:
        """Store one finalized decision item."""
        self.items.append(item)


def _in_process_lambda_invoker(store: _FakeDynamoStore) -> Any:
    """Route Lambda invocations straight into process_guardrail_event and the fake store."""

    def invoke(function_name: str, payload: bytes) -> dict[str, Any]:
        event = json.loads(payload.decode("utf-8"))
        # The real Lambda logs to its own log group, not the ECS task's stdout.
        response = process_guardrail_event(
            event, policy=POLICY, store=store, log=lambda *_, **__: None
        )
        return {"StatusCode": 200, "PayloadBytes": json.dumps(response).encode("utf-8")}

    return invoke


def _exploding_lambda_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
    """Fail the test if Guardrail Lambda is invoked for an escalated case."""
    raise AssertionError("Guardrail Lambda must not be invoked when recommendation escalates")


def _failing_lambda_invoker(function_name: str, payload: bytes) -> dict[str, Any]:
    """Simulate a Guardrail Lambda runtime crash."""
    return {
        "StatusCode": 200,
        "FunctionError": "Unhandled",
        "PayloadBytes": b'{"errorMessage": "DynamoDB AccessDenied"}',
    }


def _copy_app_002(workdir: Path) -> Path:
    """Copy the committed APP-002 prepared input into an isolated working directory."""
    inputs_dir = workdir / "data" / "risk_scoring_outputs"
    inputs_dir.mkdir(parents=True)
    raw = (PREPARED_INPUTS / "APP-002.json").read_text(encoding="utf-8")
    (inputs_dir / "APP-002.json").write_text(raw, encoding="utf-8")
    return inputs_dir


def _stdout_lines(capsys) -> list[dict[str, Any]]:
    """Parse JSON lines written to stdout for CloudWatch Logs."""
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated working directory with Foundry-only env vars and no fallback."""
    monkeypatch.chdir(tmp_path)
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var, value in FOUNDRY_ONLY_ENV.items():
        monkeypatch.setenv(var, value)
    return tmp_path


# ---------- CLI guards (fail-closed) ----------


def test_ecs_runner_main_without_guardrail_lambda_name_exits_with_status_1(workdir):
    _copy_app_002(workdir)

    assert main(["APP-002"]) == 1


def test_ecs_runner_main_without_guardrail_lambda_name_logs_missing_env(workdir, capsys):
    _copy_app_002(workdir)

    main(["APP-002"])

    assert "GUARDRAIL_LAMBDA_NAME" in _stdout_lines(capsys)[-1]["error"]


def test_ecs_runner_main_unprepared_case_exits_with_usage_error(workdir, monkeypatch):
    monkeypatch.setenv("GUARDRAIL_LAMBDA_NAME", "underwriting-guardrail")

    assert main(["APP-999"]) == USAGE_ERROR


# ---------- End-to-end Foundry-only -> Guardrail Lambda -> DynamoDB ----------


async def test_ecs_runner_valid_case_runs_foundry_only_and_exits_0(tmp_path):
    inputs_dir = _copy_app_002(tmp_path)
    store = _FakeDynamoStore()
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_in_process_lambda_invoker(store)
    )
    settings = Settings.from_env(FOUNDRY_ONLY_ENV)

    status = await run_cases(
        ["APP-002"],
        settings,
        guardrail_check=guardrail_client,
        model_factory=lambda _: model(MEMO_OK),
        inputs_dir=inputs_dir,
        artifacts_dir=tmp_path / "artifacts",
        retry_policy=FAST_RETRY,
    )

    assert status == 0


async def test_ecs_runner_valid_case_persists_final_decision_via_lambda_to_dynamodb(tmp_path):
    inputs_dir = _copy_app_002(tmp_path)
    store = _FakeDynamoStore()
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_in_process_lambda_invoker(store)
    )
    settings = Settings.from_env(FOUNDRY_ONLY_ENV)

    await run_cases(
        ["APP-002"],
        settings,
        guardrail_check=guardrail_client,
        model_factory=lambda _: model(MEMO_OK),
        inputs_dir=inputs_dir,
        artifacts_dir=tmp_path / "artifacts",
        retry_policy=FAST_RETRY,
    )

    assert (store.items[0]["case_id"], store.items[0]["decision"]) == ("APP-002", "refer")


async def test_ecs_runner_valid_case_logs_attempt_then_confirmed_result_to_stdout(tmp_path, capsys):
    inputs_dir = _copy_app_002(tmp_path)
    store = _FakeDynamoStore()
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_in_process_lambda_invoker(store)
    )
    settings = Settings.from_env(FOUNDRY_ONLY_ENV)

    await run_cases(
        ["APP-002"],
        settings,
        guardrail_check=guardrail_client,
        model_factory=lambda _: model(MEMO_OK),
        inputs_dir=inputs_dir,
        artifacts_dir=tmp_path / "artifacts",
        retry_policy=FAST_RETRY,
    )

    assert [line["event"] for line in _stdout_lines(capsys)] == ["attempt", "result"]


async def test_ecs_runner_valid_case_logs_no_trace_id(tmp_path, capsys):
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_in_process_lambda_invoker(_FakeDynamoStore())
    )

    await run_cases(
        ["APP-002"],
        Settings.from_env(FOUNDRY_ONLY_ENV),
        guardrail_check=guardrail_client,
        model_factory=lambda _: model(MEMO_OK),
        inputs_dir=_copy_app_002(tmp_path),
        artifacts_dir=tmp_path / "artifacts",
        retry_policy=FAST_RETRY,
    )

    assert all("trace_id" not in line for line in _stdout_lines(capsys))


async def test_ecs_runner_lambda_failure_fails_closed_with_guardrail_invocation_error(tmp_path):
    inputs_dir = _copy_app_002(tmp_path)
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_failing_lambda_invoker
    )
    settings = Settings.from_env(FOUNDRY_ONLY_ENV)

    with pytest.raises(GuardrailInvocationError):
        await run_cases(
            ["APP-002"],
            settings,
            guardrail_check=guardrail_client,
            model_factory=lambda _: model(MEMO_OK),
            inputs_dir=inputs_dir,
            artifacts_dir=tmp_path / "artifacts",
            retry_policy=FAST_RETRY,
        )


# ---------- Adversarial untrusted-LLM test ----------


async def test_ecs_runner_misbehaving_llm_escalates_without_invoking_guardrail_lambda(
    tmp_path, capsys
):
    inputs_dir = _copy_app_002(tmp_path)
    guardrail_client = LambdaGuardrailClient(
        "underwriting-guardrail", invoker=_exploding_lambda_invoker
    )
    settings = Settings.from_env(FOUNDRY_ONLY_ENV)

    await run_cases(
        ["APP-002"],
        settings,
        guardrail_check=guardrail_client,
        model_factory=lambda _: model(
            MEMO_NAMES_A_DECISION, MEMO_NAMES_A_DECISION, MEMO_NAMES_A_DECISION
        ),
        inputs_dir=inputs_dir,
        artifacts_dir=tmp_path / "artifacts",
        retry_policy=FAST_RETRY,
    )

    assert _stdout_lines(capsys)[-1]["escalation_reason"] == ESC_STAGE_FAILURE
