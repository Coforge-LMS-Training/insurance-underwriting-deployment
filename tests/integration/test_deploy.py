"""The deployment entry point: its commands, and the JSON lines it writes for CloudWatch.

Each test runs `main` in an empty working directory with dummy keys, on cases that need no
model call, so nothing reaches the network.
"""

import json
from pathlib import Path

import pytest

from underwriting.config import Settings
from underwriting.deploy import USAGE_ERROR, main, parse_args, recommendation_prompt

# Every variable the entry point reads; each test sets only the ones it needs.
ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_RESOURCE",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "OPENAI_API_KEY",
    "UNDERWRITING_MODEL",
    "UNDERWRITING_FALLBACK_MODEL",
    "UNDERWRITING_EFFORT",
    "UNDERWRITING_MAX_OUTPUT_TOKENS",
    "UNDERWRITING_REQUEST_TIMEOUT_S",
    "UNDERWRITING_NODE_TIMEOUT_S",
    "UNDERWRITING_FAULT_MODE",
    "UNDERWRITING_FAULT_FAILURES",
]
# APP-004 is incomplete, so intake escalates it before any model call.
OFFLINE_CASE = "APP-004"
# The inputs `prepare` saved for the deployed agent.
PREPARED_INPUTS = Path(__file__).resolve().parents[2] / "data" / "risk_scoring_outputs"


@pytest.fixture
def workdir(tmp_path, monkeypatch) -> Path:
    """An empty working directory with no .env, so only the dummy keys set here are seen."""
    monkeypatch.chdir(tmp_path)
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "test-resource")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return tmp_path


def _lines(capsys) -> list[dict]:
    """What the entry point wrote to stdout, one JSON object per line."""
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _copy_input(workdir: Path, **changes) -> None:
    """APP-002's saved input, copied into the working directory with any changes given."""
    saved = json.loads((PREPARED_INPUTS / "APP-002.json").read_text(encoding="utf-8"))
    inputs = workdir / "data" / "risk_scoring_outputs"
    inputs.mkdir(parents=True)
    (inputs / "APP-002.json").write_text(json.dumps({**saved, **changes}))


def _stale_input(workdir: Path) -> None:
    """APP-002's saved input, as if prepared under another policy."""
    _copy_input(workdir, policy_hash="other")


# Commands


def test_deploy_prepare_command_takes_one_or_more_case_ids():
    assert parse_args(["prepare", "APP-001", "APP-002"]).case_ids == ["APP-001", "APP-002"]


def test_deploy_recommend_command_takes_one_or_more_case_ids():
    assert parse_args(["recommend", "APP-001", "APP-002"]).case_ids == ["APP-001", "APP-002"]


def test_deploy_prepare_of_an_unknown_case_exits_with_a_usage_error(workdir):
    assert main(["prepare", "APP-999"]) == USAGE_ERROR


def test_deploy_on_prem_uses_the_local_model_prompt():
    assert recommendation_prompt(Settings(provider="ollama")) == "recommendation_local_v1"


def test_deploy_with_claude_keeps_the_evaluated_prompt():
    assert recommendation_prompt(Settings()) == "recommendation_v2"


# prepare, end to end


def test_deploy_prepare_of_an_incomplete_application_exits_with_status_0(workdir):
    assert main(["prepare", OFFLINE_CASE]) == 0


def test_deploy_prepare_writes_one_json_line_per_attempt_then_the_outcome(workdir, capsys):
    main(["prepare", OFFLINE_CASE])

    assert [line["event"] for line in _lines(capsys)] == ["attempt", "result"]


def test_deploy_prepare_every_line_names_its_case_and_run(workdir, capsys):
    main(["prepare", OFFLINE_CASE])

    assert all(line["case_id"] and line["run_id"] for line in _lines(capsys))


def test_deploy_prepare_of_an_incomplete_application_logs_its_escalation(workdir, capsys):
    main(["prepare", OFFLINE_CASE])

    assert _lines(capsys)[-1]["escalation_reason"] == "ESC_INCOMPLETE_APPLICATION"


def test_deploy_prepare_of_an_incomplete_application_saves_no_input(workdir):
    main(["prepare", OFFLINE_CASE])

    assert not (workdir / "data" / "risk_scoring_outputs").exists()


# recommend, end to end


def test_deploy_recommend_of_an_unprepared_case_exits_with_a_usage_error(workdir):
    assert main(["recommend", "APP-002"]) == USAGE_ERROR


def test_deploy_recommend_of_an_unprepared_case_names_the_missing_input(workdir, capsys):
    main(["recommend", "APP-002"])

    assert "for ['APP-002']; prepare them first" in _lines(capsys)[0]["error"]


def test_deploy_recommend_of_an_input_from_another_policy_exits_with_status_1(workdir):
    _stale_input(workdir)

    assert main(["recommend", "APP-002"]) == 1


def test_deploy_recommend_of_an_input_from_another_policy_saves_no_result(workdir):
    _stale_input(workdir)

    main(["recommend", "APP-002"])

    assert not (workdir / "artifacts" / "results").exists()


def test_deploy_recommend_without_an_api_key_names_the_missing_key(workdir, monkeypatch, capsys):
    _copy_input(workdir)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY")

    main(["recommend", "APP-002"])

    assert "ANTHROPIC_FOUNDRY_API_KEY is not set" in _lines(capsys)[-1]["error"]
