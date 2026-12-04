"""The CLI: its commands, and the trace it prints, from service runs with a scripted model.

The printed trace is the report's evidence for each case, so these tests read it as plain
text, the way it appears in a terminal screenshot.
"""

import re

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
from underwriting.cli import langfuse_from_env, main, parse_args, render_run
from underwriting.observability import AttemptRecord
from underwriting.schemas import GuardrailFinding
from underwriting.service import RunResult

PRECEDENCE_BREACH = GuardrailFinding(
    check="decision_precedence", detail="proposed approve; the decision precedence gives refer"
)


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


async def test_cli_full_trace_prints_nested_fields_as_indented_json(tmp_path):
    text, _ = await _printed(tmp_path, full=True)

    assert re.search(r'"validated_application": \{\s*│', text)
