"""The CLI: its commands, and the trace it prints, from service runs with a scripted model.

The printed trace is the report's evidence for each case, so these tests read it as plain
text, the way it appears in a terminal screenshot.
"""

import json
import re
from pathlib import Path
from uuid import uuid4

import pytest
from langfuse import Langfuse
from rich.console import Console, RenderableType

from tests.fakes import NoResponse, ScriptedAdapter
from tests.integration.cases import (
    BAD_OUTPUT,
    FULL_RUN,
    INTAKE_OK,
    MEMO_OK,
    NO_CLAIMS_HISTORY,
    RAW_APPLICATION,
    model,
    process,
)
from underwriting.agents.recommendation import LOCAL_PROMPT_VERSION
from underwriting.cli import langfuse_from_env, main, parse_args, render_run
from underwriting.observability import AttemptRecord
from underwriting.schemas import GuardrailFinding
from underwriting.service import RunResult

PRECEDENCE_BREACH = GuardrailFinding(
    check="decision_precedence", detail="proposed approve; the decision precedence gives refer"
)
# Every variable the CLI reads; each test sets only the ones it needs.
CLI_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_RESOURCE",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "OPENAI_API_KEY",
    "UNDERWRITING_FALLBACK_PROVIDER",
    "BEDROCK_MODEL",
    "UNDERWRITING_MODEL",
    "UNDERWRITING_FALLBACK_MODEL",
    "UNDERWRITING_EFFORT",
    "UNDERWRITING_MAX_OUTPUT_TOKENS",
    "UNDERWRITING_REQUEST_TIMEOUT_S",
    "UNDERWRITING_NODE_TIMEOUT_S",
    "UNDERWRITING_FAULT_MODE",
    "UNDERWRITING_FAULT_FAILURES",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
]
# APP-004 is incomplete, so intake escalates it before any model call: a whole CLI run
# with no network.
OFFLINE_CASE = "APP-004"


def _text(renderable: RenderableType) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text()


async def _printed(
    tmp_path, scripted: ScriptedAdapter | None = None, *, full: bool = False, **options
) -> tuple[str, list[AttemptRecord]]:
    attempts: list[AttemptRecord] = []
    result = await process(tmp_path, scripted, attempts=attempts, **options)
    return _text(render_run(result, attempts, full=full)), attempts


async def _rejected_approval(tmp_path) -> RunResult:
    """APP-002's result as if the guardrail had turned a proposed approval into a referral."""
    result = await process(tmp_path)
    final = result.final_recommendation
    approval = final.recommendation.model_copy(
        update={"decision": "approve", "headline": "Approve: a low-risk trattoria."}
    )
    rejected = final.model_copy(
        update={"recommendation": approval, "guardrail_findings": [PRECEDENCE_BREACH]}
    )
    return result.model_copy(update={"final_recommendation": rejected})


def _panels(text: str) -> list[tuple[str, str]]:
    """Each agent panel's (stage, attempt), from its title, in printed order."""
    return re.findall(r"(\w+) · attempt (\d+)", text)


@pytest.fixture
def workdir(tmp_path, monkeypatch) -> Path:
    """A working directory for `main`: artifacts land in it, and it has no .env, so the
    CLI sees only the dummy keys set here. Building the models with them makes no call."""
    monkeypatch.chdir(tmp_path)
    for var in CLI_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "test-resource")
    return tmp_path


def _saved_results(workdir: Path) -> list[Path]:
    return list((workdir / "artifacts" / "results" / OFFLINE_CASE).glob("*.json"))


def _traced(workdir: Path) -> list[dict]:
    """The attempt records the CLI wrote to its JSONL trace."""
    text = (workdir / "artifacts" / "traces.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture
def finished_run_id(workdir) -> str:
    """The run_id of one finished CLI run of the offline case."""
    main(["run", OFFLINE_CASE])
    return _saved_results(workdir)[0].stem


# Commands


def test_cli_run_command_takes_one_or_more_case_ids():
    assert parse_args(["run", "APP-002", "APP-003"]).case_ids == ["APP-002", "APP-003"]


def test_cli_resume_command_takes_a_case_id_and_run_id():
    args = parse_args(["resume", "APP-002", "run-1"])

    assert (args.command, args.case_id, args.run_id) == ("resume", "APP-002", "run-1")


def test_cli_unknown_case_id_exits_with_a_usage_error():
    # Fails before any configuration is read or any model is called.
    assert main(["run", "APP-999"]) == 2


def test_cli_run_command_prints_compact_panels_by_default():
    assert parse_args(["run", "APP-002"]).full is False


def test_cli_full_flag_asks_for_complete_panels():
    assert parse_args(["run", "--full", "APP-002"]).full is True


def test_cli_without_langfuse_keys_has_no_langfuse_client():
    assert langfuse_from_env({}) is None


@pytest.fixture
def langfuse_from_keys():
    # A fresh key gets its own client resources; nothing is sent, as no span is started.
    client = langfuse_from_env(
        {"LANGFUSE_PUBLIC_KEY": f"pk-lf-{uuid4()}", "LANGFUSE_SECRET_KEY": "sk-lf-test"}
    )
    yield client
    if client is not None:
        client.shutdown()


def test_cli_with_both_langfuse_keys_has_a_langfuse_client(langfuse_from_keys):
    assert isinstance(langfuse_from_keys, Langfuse)


def test_cli_invalid_setting_exits_with_status_1(workdir, monkeypatch):
    monkeypatch.setenv("UNDERWRITING_EFFORT", "extreme")

    assert main(["run", OFFLINE_CASE]) == 1


# The run command, end to end


def test_cli_run_of_an_incomplete_application_exits_with_status_0(workdir):
    assert main(["run", OFFLINE_CASE]) == 0


def test_cli_run_of_an_incomplete_application_prints_its_escalation(workdir, capsys):
    main(["run", OFFLINE_CASE])

    assert "Escalated: ESC_INCOMPLETE_APPLICATION" in capsys.readouterr().out


def test_cli_run_of_one_case_saves_one_result_file(workdir):
    main(["run", OFFLINE_CASE])

    assert len(_saved_results(workdir)) == 1


def test_cli_run_of_one_case_prints_the_result_path(workdir, capsys):
    main(["run", OFFLINE_CASE])

    assert f"Saved artifacts/results/{OFFLINE_CASE}/" in capsys.readouterr().out


def test_cli_run_of_an_incomplete_application_traces_only_intake(workdir):
    main(["run", OFFLINE_CASE])

    assert [record["stage"] for record in _traced(workdir)] == ["intake"]


def test_cli_run_of_an_incomplete_application_calls_no_model(workdir):
    # The premise of the offline CLI tests: no record lists a model call.
    main(["run", OFFLINE_CASE])

    assert [record["usage"] for record in _traced(workdir)] == [[]]


def test_cli_run_on_ollama_gives_the_recommendation_agent_the_local_prompt(workdir, monkeypatch):
    monkeypatch.setenv("UNDERWRITING_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:9b")
    monkeypatch.setattr("underwriting.cli.build_model_adapter", lambda *_, **__: model(*FULL_RUN))

    main(["run", "APP-002"])

    traced = {record["stage"]: record["prompt_version"] for record in _traced(workdir)}
    assert traced["recommendation"] == LOCAL_PROMPT_VERSION


def test_cli_run_without_an_api_key_exits_with_status_1(workdir, monkeypatch):
    # The key is checked when the case's model is built, inside the run.
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY")

    assert main(["run", OFFLINE_CASE]) == 1


def test_cli_run_without_an_api_key_names_the_missing_key(workdir, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY")

    main(["run", OFFLINE_CASE])

    assert "ANTHROPIC_FOUNDRY_API_KEY is not set" in capsys.readouterr().err


def test_cli_run_of_the_same_case_twice_saves_two_results(workdir):
    main(["run", OFFLINE_CASE, OFFLINE_CASE])

    assert len(_saved_results(workdir)) == 2


# The resume command, end to end


def test_cli_resume_of_a_run_that_never_ran_exits_with_status_1(workdir):
    assert main(["resume", OFFLINE_CASE, "no-such-run"]) == 1


def test_cli_resume_of_a_finished_run_exits_with_status_1(workdir, finished_run_id):
    assert main(["resume", OFFLINE_CASE, finished_run_id]) == 1


def test_cli_resume_of_a_finished_run_says_why_it_was_refused(workdir, finished_run_id, capsys):
    capsys.readouterr()  # drop the first run's output

    main(["resume", OFFLINE_CASE, finished_run_id])

    assert "has already finished" in capsys.readouterr().err


def test_cli_resume_of_a_run_whose_result_was_lost_saves_it_again(workdir, finished_run_id):
    _saved_results(workdir)[0].unlink()

    main(["resume", OFFLINE_CASE, finished_run_id])

    assert [path.stem for path in _saved_results(workdir)] == [finished_run_id]


def test_cli_resume_of_a_run_whose_result_was_lost_prints_its_outcome(
    workdir, finished_run_id, capsys
):
    _saved_results(workdir)[0].unlink()
    capsys.readouterr()  # drop the first run's output

    main(["resume", OFFLINE_CASE, finished_run_id])

    assert "Escalated: ESC_INCOMPLETE_APPLICATION" in capsys.readouterr().out


# Fault injection: the notice is printed when the faulted case's model is built, before
# the service runs; resuming a run that never ran then stops without any model call.


@pytest.mark.parametrize(
    ("mode", "notice"),
    [
        ("transient", "Fault injection (transient): APP-002, its first 2 risk scoring calls"),
        ("persistent", "Fault injection (persistent): every APP-002 risk scoring call times out"),
    ],
    ids=["transient", "persistent"],
)
def test_cli_fault_mode_prints_a_notice_for_the_faulted_case(
    workdir, monkeypatch, capsys, mode, notice
):
    monkeypatch.setenv("UNDERWRITING_FAULT_MODE", mode)

    main(["resume", "APP-002", "no-such-run"])

    assert notice in capsys.readouterr().out


def test_cli_fault_mode_prints_no_notice_for_another_case(workdir, monkeypatch, capsys):
    monkeypatch.setenv("UNDERWRITING_FAULT_MODE", "persistent")

    main(["run", OFFLINE_CASE])

    assert "Fault injection" not in capsys.readouterr().out


# The printed trace: one panel per agent attempt (PLAN.md Phase 3)


async def test_cli_trace_shows_one_panel_per_agent_in_order(tmp_path):
    text, _ = await _printed(tmp_path)

    assert _panels(text) == [
        ("intake", "1"),
        ("enrichment", "1"),
        ("risk_scoring", "1"),
        ("recommendation", "1"),
    ]


async def test_cli_trace_leaves_out_another_cases_attempt_with_the_same_run_id(tmp_path):
    attempts: list[AttemptRecord] = []
    result = await process(tmp_path, attempts=attempts)
    other_case = attempts[0].model_copy(update={"case_id": "APP-001", "stage": "other_case"})

    text = _text(render_run(result, [*attempts, other_case]))

    assert "other_case" not in text


async def test_cli_trace_shows_every_attempt_of_a_retried_stage(tmp_path):
    text, _ = await _printed(tmp_path, model(BAD_OUTPUT, *FULL_RUN))

    assert _panels(text)[:2] == [("intake", "1"), ("intake", "2")]


async def test_cli_trace_shows_what_the_agent_received(tmp_path):
    text, _ = await _printed(tmp_path)

    assert '"business_id": "BUS-002"' in text


async def test_cli_trace_shows_what_the_agent_produced(tmp_path):
    text, _ = await _printed(tmp_path)

    assert '"decision": "refer"' in text


async def test_cli_trace_shows_each_attempts_duration(tmp_path):
    text, attempts = await _printed(tmp_path, model(*FULL_RUN, delay_s=0.05))

    assert f"{attempts[0].duration_ms:.0f} ms" in text


async def test_cli_trace_shows_each_attempts_tokens(tmp_path):
    # The scripted model reports 10 input and 2 output tokens per call.
    text, _ = await _printed(tmp_path)

    assert "10 in / 2 out tokens" in text


async def test_cli_trace_shows_a_call_with_unreported_usage(tmp_path):
    # Intake's first call times out, so its usage is unknown; the retry answers.
    text, _ = await _printed(tmp_path, model(NoResponse(), *FULL_RUN))

    assert "+ 1 call with usage unreported" in text


async def test_cli_trace_shows_why_an_attempt_failed(tmp_path):
    text, _ = await _printed(tmp_path, model(BAD_OUTPUT, *FULL_RUN))

    assert "StructuredOutputError: bad output" in text


async def test_cli_trace_shows_an_attempt_cancelled_by_the_node_timeout(tmp_path):
    attempts: list[AttemptRecord] = []
    result = await process(tmp_path, attempts=attempts)
    cancelled = attempts[0].model_copy(update={"status": "cancelled", "output": None})

    text = _text(render_run(result, [cancelled]))

    assert "Cancelled by the node timeout" in text


async def test_cli_compact_trace_prints_data_that_is_not_an_object_on_one_line(tmp_path):
    attempts: list[AttemptRecord] = []
    result = await process(tmp_path, attempts=attempts)
    listed = attempts[0].model_copy(update={"output": ["CLM-002-01", "CLM-002-02"]})

    text = _text(render_run(result, [listed]))

    assert '["CLM-002-01", "CLM-002-02"]' in text


# The printed outcome


async def test_cli_outcome_shows_the_final_decision(tmp_path):
    text, _ = await _printed(tmp_path)

    assert "Decision: refer" in text


async def test_cli_outcome_shows_the_score(tmp_path):
    text, _ = await _printed(tmp_path)

    assert "Score: 55" in text


async def test_cli_outcome_shows_the_escalation_reason(tmp_path):
    text, _ = await _printed(
        tmp_path, model(), raw_application={**RAW_APPLICATION, "locations": None}
    )

    assert "Escalated: ESC_INCOMPLETE_APPLICATION" in text


async def test_cli_outcome_of_an_incomplete_application_names_the_missing_field(tmp_path):
    text, _ = await _printed(
        tmp_path, model(), raw_application={**RAW_APPLICATION, "locations": None}
    )

    assert "Application field locations: missing" in text


async def test_cli_outcome_of_missing_records_names_the_missing_source(tmp_path):
    text, _ = await _printed(tmp_path, model(INTAKE_OK), records=NO_CLAIMS_HISTORY)

    assert "Missing record: claims_history" in text


async def test_cli_outcome_of_a_technical_failure_names_the_failed_stage(tmp_path):
    # Three bad outputs use up intake's attempts.
    text, _ = await _printed(tmp_path, model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert "Failed stage: intake (StructuredOutputError: bad output)" in text


async def test_cli_outcome_after_a_guardrail_referral_headline_names_the_referral(tmp_path):
    result = await _rejected_approval(tmp_path)

    text = _text(render_run(result, []))

    assert "Headline: Refer: " in text


async def test_cli_outcome_labels_the_summary_as_unverified_model_text(tmp_path):
    text, _ = await _printed(tmp_path)

    assert f"Summary (model-written, unverified): {MEMO_OK.summary}" in text


async def test_cli_outcome_after_a_guardrail_referral_labels_the_rejected_proposal(tmp_path):
    result = await _rejected_approval(tmp_path)

    text = _text(render_run(result, []))

    assert "Proposed: Approve: a low-risk trattoria." in text


# Compact panels by default; --full prints the complete JSON


async def test_cli_compact_trace_prints_each_field_on_one_line(tmp_path):
    # Recommendation's validated_application is nested; compact prints it inline.
    text, _ = await _printed(tmp_path)

    assert '"validated_application": {"' in text


async def test_cli_compact_trace_wraps_a_long_field_instead_of_cutting_it(tmp_path):
    # A field several panel widths long; its last word is printed only if nothing is cut.
    attempts: list[AttemptRecord] = []
    result = await process(tmp_path, attempts=attempts)
    long_field = attempts[0].model_copy(update={"output": {"note": "word " * 100 + "LAST"}})

    text = _text(render_run(result, [long_field]))

    assert "LAST" in text


async def test_cli_full_trace_prints_nested_fields_as_indented_json(tmp_path):
    text, _ = await _printed(tmp_path, full=True)

    assert re.search(r'"validated_application": \{\s*│', text)
