"""The recommendation on a prepared input: only recommendation and the guardrail run."""

from dataclasses import replace
from pathlib import Path

import pytest

from tests.fakes import ScriptedAdapter, error_from
from tests.integration.cases import (
    BAD_OUTPUT,
    FAST_RETRY,
    MEMO_OK,
    dependencies,
    model,
    run,
)
from underwriting.agents.recommendation import LOCAL_PROMPT_VERSION
from underwriting.graph import build_recommendation_graph, open_checkpointer
from underwriting.observability import AttemptRecord
from underwriting.schemas import RecommendationInput
from underwriting.service import (
    CaseIdMismatchError,
    InputPolicyMismatchError,
    RunResult,
    load_recommendation_input,
    run_recommendation,
)


async def _prepared_input() -> RecommendationInput:
    """APP-002's input, as `prepare` would save it, from a scripted full run as 'run-1'."""
    final = await run()
    return RecommendationInput(
        case_id="APP-002",
        source_run_id="run-1",
        policy_version=final["policy_version"],
        policy_hash=final["policy_hash"],
        validated_application=final["validated_application"],
        enrichment_data=final["enrichment_data"],
        risk_assessment=final["risk_assessment"],
    )


async def _recommend(
    tmp_path: Path,
    scripted: ScriptedAdapter | None = None,
    *,
    prepared: RecommendationInput | None = None,
    attempts: list[AttemptRecord] | None = None,
) -> RunResult:
    """Recommend APP-002 as run 'rec-1', with checkpoints and results under tmp_path."""
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        return await run_recommendation(
            prepared or await _prepared_input(),
            graph=build_recommendation_graph(
                retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer
            ),
            deps=dependencies(scripted or model(MEMO_OK), attempts=attempts),
            results_dir=tmp_path / "results",
            run_id="rec-1",
        )


def _save(tmp_path: Path, prepared: RecommendationInput, name: str = "APP-002") -> Path:
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir(exist_ok=True)
    (inputs_dir / f"{name}.json").write_text(prepared.model_dump_json(), encoding="utf-8")
    return inputs_dir


# A prepared case


async def test_recommend_prepared_case_reaches_the_domain_decision(tmp_path):
    # DOMAIN.md: APP-002 scores 55, in the refer band.
    result = await _recommend(tmp_path)

    assert result.final_recommendation.decision == "refer"


async def test_recommend_prepared_case_runs_only_the_recommendation_agent(tmp_path):
    attempts: list[AttemptRecord] = []

    await _recommend(tmp_path, attempts=attempts)

    assert [a.stage for a in attempts] == ["recommendation"]


async def test_recommend_prepared_case_passes_the_guardrail(tmp_path):
    result = await _recommend(tmp_path)

    assert result.final_recommendation.guardrail_findings == []


async def test_recommend_result_names_the_run_that_prepared_its_input(tmp_path):
    assert (await _recommend(tmp_path)).source_run_id == "run-1"


async def test_recommend_result_has_its_own_run_id(tmp_path):
    assert (await _recommend(tmp_path)).run_id == "rec-1"


async def test_recommend_result_holds_the_prepared_score(tmp_path):
    result = await _recommend(tmp_path)

    assert (result.risk_assessment.score_min, result.risk_assessment.score_max) == (55, 55)


async def test_recommend_writes_its_result_file(tmp_path):
    await _recommend(tmp_path)

    assert (tmp_path / "results" / "APP-002" / "rec-1.json").exists()


async def test_recommend_failing_recommendation_escalates_as_a_stage_failure(tmp_path):
    result = await _recommend(tmp_path, model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert (result.escalation_reason, result.failure.stage) == (
        "ESC_STAGE_FAILURE",
        "recommendation",
    )


async def test_recommend_attempt_records_the_prompt_version_it_used(tmp_path):
    attempts: list[AttemptRecord] = []
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        deps = replace(
            dependencies(model(MEMO_OK), attempts=attempts),
            recommendation_prompt=LOCAL_PROMPT_VERSION,
        )

        await run_recommendation(
            await _prepared_input(),
            graph=build_recommendation_graph(
                retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer
            ),
            deps=deps,
            results_dir=tmp_path / "results",
        )

    assert [a.prompt_version for a in attempts] == [LOCAL_PROMPT_VERSION]


# Inputs that are refused


async def test_recommend_input_from_another_policy_is_rejected(tmp_path):
    prepared = (await _prepared_input()).model_copy(update={"policy_hash": "other"})

    with pytest.raises(InputPolicyMismatchError):
        await _recommend(tmp_path, prepared=prepared)


async def test_recommend_input_from_another_policy_runs_no_agent(tmp_path):
    prepared = (await _prepared_input()).model_copy(update={"policy_version": "v0"})
    scripted = model(MEMO_OK)

    await error_from(_recommend(tmp_path, scripted, prepared=prepared))

    assert scripted.prompts == []


# Loading a saved input


async def test_load_recommendation_input_reads_back_the_saved_input(tmp_path):
    prepared = await _prepared_input()

    assert load_recommendation_input(_save(tmp_path, prepared), "APP-002") == prepared


async def test_load_recommendation_input_for_another_case_is_rejected(tmp_path):
    inputs_dir = _save(tmp_path, await _prepared_input(), name="APP-003")

    with pytest.raises(CaseIdMismatchError):
        load_recommendation_input(inputs_dir, "APP-003")
