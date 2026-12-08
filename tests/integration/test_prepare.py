"""Preparing the recommendation agent's input: a case run up to risk scoring, then saved."""

from pathlib import Path

import pytest

from tests.fakes import ScriptedAdapter
from tests.integration.cases import (
    BAD_OUTPUT,
    ENRICHMENT_OK,
    FAST_RETRY,
    INTAKE_OK,
    MEMO_OK,
    POLICY,
    RAW_APPLICATION,
    SCORING_OK,
    dependencies,
    model,
)
from underwriting.graph import build_graph, open_checkpointer
from underwriting.observability import AttemptRecord
from underwriting.schemas import RecommendationInput
from underwriting.service import (
    RunAlreadyExistsError,
    RunResult,
    prepare_recommendation_input,
    resume_run,
)

# Up to risk scoring: no memo is scripted, so a recommendation call would find nothing to return.
TO_RISK_SCORING = (INTAKE_OK, ENRICHMENT_OK, SCORING_OK)
INCOMPLETE_APPLICATION = {**RAW_APPLICATION, "locations": None}


async def _prepare(
    tmp_path: Path,
    scripted: ScriptedAdapter | None = None,
    *,
    raw_application: dict = RAW_APPLICATION,
    attempts: list[AttemptRecord] | None = None,
    run_id: str = "run-1",
) -> RecommendationInput | RunResult:
    """Prepare APP-002, with checkpoints, results and inputs under tmp_path."""
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        return await prepare_recommendation_input(
            "APP-002",
            raw_application,
            graph=build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer),
            deps=dependencies(scripted or model(*TO_RISK_SCORING), attempts=attempts),
            results_dir=tmp_path / "results",
            inputs_dir=tmp_path / "inputs",
            run_id=run_id,
        )


async def _prepared(tmp_path: Path, **options) -> RecommendationInput:
    """A case expected to reach recommendation; anything else fails the test."""
    outcome = await _prepare(tmp_path, **options)
    if not isinstance(outcome, RecommendationInput):
        raise AssertionError(f"expected a recommendation input, got {outcome}")
    return outcome


async def _escalated(tmp_path: Path, scripted=None, **options) -> RunResult:
    """A case expected to escalate before recommendation; anything else fails the test."""
    outcome = await _prepare(tmp_path, scripted, **options)
    if not isinstance(outcome, RunResult):
        raise AssertionError(f"expected an escalated result, got {outcome}")
    return outcome


def _saved_input(tmp_path: Path) -> RecommendationInput:
    text = (tmp_path / "inputs" / "APP-002.json").read_text(encoding="utf-8")
    return RecommendationInput.model_validate_json(text)


# A case that reaches risk scoring


async def test_prepare_scored_case_returns_the_recommendation_input(tmp_path):
    assert isinstance(await _prepare(tmp_path), RecommendationInput)


async def test_prepare_scored_case_runs_no_stage_after_risk_scoring(tmp_path):
    attempts: list[AttemptRecord] = []

    await _prepare(tmp_path, attempts=attempts)

    assert [a.stage for a in attempts] == ["intake", "enrichment", "risk_scoring"]


async def test_prepare_scored_case_holds_the_domain_score(tmp_path):
    # DOMAIN.md's worked example: APP-002 scores 55.
    prepared = await _prepared(tmp_path)

    assert (prepared.risk_assessment.score_min, prepared.risk_assessment.score_max) == (55, 55)


async def test_prepare_scored_case_names_the_run_that_produced_it(tmp_path):
    assert (await _prepared(tmp_path)).source_run_id == "run-1"


async def test_prepare_scored_case_records_the_policy_hash(tmp_path):
    assert (await _prepared(tmp_path)).policy_hash == POLICY.content_hash


async def test_prepare_scored_case_saves_the_input_named_by_case_id(tmp_path):
    prepared = await _prepared(tmp_path)

    assert _saved_input(tmp_path) == prepared


async def test_prepare_scored_case_saves_no_result(tmp_path):
    await _prepare(tmp_path)

    assert not (tmp_path / "results").exists()


async def test_prepare_again_replaces_the_saved_input(tmp_path):
    await _prepare(tmp_path)
    second = await _prepared(tmp_path, run_id="run-2")

    assert _saved_input(tmp_path).source_run_id == second.source_run_id


async def test_prepare_reused_run_id_is_rejected(tmp_path):
    await _prepare(tmp_path)

    with pytest.raises(RunAlreadyExistsError):
        await _prepare(tmp_path)


async def test_prepared_run_resumes_locally_to_a_final_decision(tmp_path):
    await _prepare(tmp_path)

    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        result = await resume_run(
            "APP-002",
            "run-1",
            graph=build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer),
            deps=dependencies(model(MEMO_OK)),
            results_dir=tmp_path / "results",
        )

    assert result.final_recommendation.decision == "refer"


# A case that escalates before recommendation


async def test_prepare_incomplete_application_returns_its_escalated_result(tmp_path):
    result = await _escalated(tmp_path, raw_application=INCOMPLETE_APPLICATION)

    assert result.escalation_reason == "ESC_INCOMPLETE_APPLICATION"


async def test_prepare_incomplete_application_saves_its_result(tmp_path):
    await _prepare(tmp_path, raw_application=INCOMPLETE_APPLICATION)

    assert (tmp_path / "results" / "APP-002" / "run-1.json").exists()


async def test_prepare_incomplete_application_saves_no_input(tmp_path):
    await _prepare(tmp_path, raw_application=INCOMPLETE_APPLICATION)

    assert not (tmp_path / "inputs").exists()


async def test_prepare_risk_scoring_failure_escalates_as_a_stage_failure(tmp_path):
    # Retries used up: the error handler escalates, so the stop after risk scoring isn't reached.
    scripted = model(INTAKE_OK, ENRICHMENT_OK, BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT)

    result = await _escalated(tmp_path, scripted)

    assert (result.escalation_reason, result.failure.stage) == ("ESC_STAGE_FAILURE", "risk_scoring")
