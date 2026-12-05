"""The service: the one entry point that runs a case, saves its result and resumes a stopped run."""

import asyncio
import json
from datetime import UTC, datetime

import pytest

from tests.fakes import ScriptedAdapter, error_from
from tests.integration.cases import (
    BAD_OUTPUT,
    ENRICHMENT_OK,
    FAST_RETRY,
    FULL_RUN,
    INTAKE_OK,
    MEMO_OK,
    NO_CLAIMS_HISTORY,
    POLICY,
    RAW_APPLICATION,
    RECORDS,
    SCORING_OK,
    config,
    dependencies,
    model,
    process,
    state,
)
from underwriting.errors import ModelRequestError
from underwriting.graph import build_graph, open_checkpointer
from underwriting.policy import DEFAULT_POLICY_PATH, Policy, load_policy
from underwriting.service import (
    CaseIdMismatchError,
    LegacyCheckpointError,
    PolicyMismatchError,
    RunAlreadyExistsError,
    RunInProgressError,
    RunNotResumableError,
    RunResult,
    resume_run,
)

INCOMPLETE_APPLICATION = {**RAW_APPLICATION, "locations": None}
# The application names a different case from the one the service was asked to run.
MISMATCHED_APPLICATION = {**RAW_APPLICATION, "case_id": "APP-OTHER"}
# A bad key or deployment: a technical failure, re-raised by the pipeline and never retried.
REJECTED = ModelRequestError("unknown deployment")


async def _resume(
    tmp_path, scripted: ScriptedAdapter, run_id: str = "run-1", *, policy: Policy = POLICY
) -> RunResult:
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        return await resume_run(
            "APP-002",
            run_id,
            graph=build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer),
            deps=dependencies(scripted, policy=policy),
            results_dir=tmp_path / "results",
        )


async def _stop_at_risk_scoring(tmp_path) -> None:
    """Run 'run-1' until risk scoring's request is rejected, which stops the run."""
    with pytest.raises(ModelRequestError):
        await process(tmp_path, model(INTAKE_OK, ENRICHMENT_OK, REJECTED))


async def _stop_slowly_at_risk_scoring(tmp_path, attempts: list | None = None) -> None:
    """Like `_stop_at_risk_scoring`, with each of the three calls before the stop taking 0.1 s."""
    with pytest.raises(ModelRequestError):
        await process(
            tmp_path,
            model(INTAKE_OK, ENRICHMENT_OK, REJECTED, delay_s=0.1),
            attempts=attempts,
        )


async def _crash_during_risk_scoring(tmp_path) -> None:
    """Run 'run-1' and cancel it during risk scoring, the way a crash or Ctrl-C stops it.

    Intake and enrichment take 0.1 s each. No error handler runs, so the latest checkpoint
    still has risk scoring to do.
    """
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            process(tmp_path, model(INTAKE_OK, ENRICHMENT_OK, SCORING_OK, delay_s=0.1)),
            timeout=0.25,
        )


async def _fail_a_resume(tmp_path, delay_s: float = 0) -> None:
    """Resume 'run-1' with risk scoring's request rejected again, which stops it once more."""
    with pytest.raises(ModelRequestError):
        await _resume(tmp_path, model(REJECTED, delay_s=delay_s))


@pytest.fixture(params=["new_version", "same_version_edited"])
def other_policy(request, tmp_path) -> Policy:
    """A policy other than the one a run started under."""
    if request.param == "new_version":
        return POLICY.model_copy(update={"policy_version": "v2"})
    # The same version number, edited in a section the code doesn't load.
    raw = json.loads(DEFAULT_POLICY_PATH.read_text())
    raw["guardrail"]["forced_referral"] = "Edited without a new version."
    path = tmp_path / "edited_policy.json"
    path.write_text(json.dumps(raw))
    return load_policy(path)


async def _stop_legacy_run_at_risk_scoring(tmp_path) -> None:
    """Like `_stop_at_risk_scoring`, for a run checkpointed before policy hashes were recorded."""
    legacy_start = {key: value for key, value in state().items() if key != "policy_hash"}
    scripted = model(INTAKE_OK, ENRICHMENT_OK, REJECTED)
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        with pytest.raises(ModelRequestError):
            await graph.ainvoke(legacy_start, config(), context=dependencies(scripted))


async def _finish_without_a_result_file(tmp_path) -> None:
    """Run 'run-1' to its decision while the result can't be written, then free the path."""
    (tmp_path / "results").write_text("a file where the results directory should be")
    with pytest.raises(OSError):
        await process(tmp_path)
    (tmp_path / "results").unlink()


# A run


async def test_service_run_returns_the_final_decision(tmp_path):
    result = await process(tmp_path)

    assert result.final_recommendation.decision == "refer"


async def test_service_run_result_has_status_decided(tmp_path):
    result = await process(tmp_path)

    assert result.status == "decided"


async def test_service_run_result_holds_the_score(tmp_path):
    result = await process(tmp_path)

    assert (result.risk_assessment.score_min, result.risk_assessment.score_max) == (55, 55)


async def test_service_run_result_names_its_thread(tmp_path):
    result = await process(tmp_path)

    assert result.thread_id == "APP-002:run-1"


async def test_service_each_run_gets_a_new_run_id(tmp_path):
    first = await process(tmp_path, run_id=None)
    second = await process(tmp_path, run_id=None)

    assert first.run_id != second.run_id


async def test_service_run_result_measures_the_case_duration(tmp_path):
    # Four model calls of at least 50 ms each, measured once for the whole case.
    result = await process(tmp_path, model(*FULL_RUN, delay_s=0.05))

    assert result.duration_ms >= 200


async def test_service_run_without_langfuse_has_no_trace_id(tmp_path):
    result = await process(tmp_path)

    assert result.trace_id is None


async def test_service_escalated_run_result_names_the_reason(tmp_path):
    result = await process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION)

    assert (result.status, result.escalation_reason) == ("escalated", "ESC_INCOMPLETE_APPLICATION")


async def test_service_escalated_run_result_has_no_final_recommendation(tmp_path):
    result = await process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION)

    assert result.final_recommendation is None


async def test_service_incomplete_application_result_names_each_field_to_complete(tmp_path):
    application = {**RAW_APPLICATION, "annual_revenue": None, "alcohol_sales_pct": None}

    result = await process(tmp_path, model(), raw_application=application)

    assert [issue.field for issue in result.validation_issues] == [
        "annual_revenue",
        "alcohol_sales_pct",
    ]


async def test_service_incomplete_application_saved_result_names_its_missing_field(tmp_path):
    await process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION)

    saved = RunResult.model_validate_json(
        (tmp_path / "results" / "APP-002" / "run-1.json").read_text()
    )

    assert [(issue.field, issue.problem) for issue in saved.validation_issues] == [
        ("locations", "missing")
    ]


@pytest.mark.parametrize(
    "records, missing",
    [
        (NO_CLAIMS_HISTORY, ["claims_history"]),
        (
            RECORDS.model_copy(update={"property_records": {}, "claims_history": {}}),
            ["property_records", "claims_history"],
        ),
    ],
    ids=["claims_history", "both"],
)
async def test_service_missing_records_result_names_each_missing_source(tmp_path, records, missing):
    result = await process(tmp_path, model(INTAKE_OK), records=records)

    assert result.missing_sources == missing


async def test_service_decided_result_has_nothing_to_resolve(tmp_path):
    result = await process(tmp_path)

    assert (result.validation_issues, result.missing_sources) == ([], [])


async def test_service_result_saved_before_escalation_details_still_loads(tmp_path):
    result = await process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION)
    earlier = result.model_dump(mode="json", exclude={"validation_issues", "missing_sources"})

    loaded = RunResult.model_validate(earlier)

    assert loaded.validation_issues == []


async def test_service_stage_failure_result_names_the_failed_stage(tmp_path):
    result = await process(tmp_path, model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert result.failure.stage == "intake"


# The result file (PLAN.md Section 8: written atomically; a failed write fails the run)


async def test_service_run_writes_its_result_file(tmp_path):
    result = await process(tmp_path)

    saved = (tmp_path / "results" / "APP-002" / "run-1.json").read_text()

    assert RunResult.model_validate_json(saved) == result


async def test_service_run_leaves_only_its_result_file(tmp_path):
    # Written to a temporary file, then renamed: no partial or temporary file remains.
    await process(tmp_path)

    assert [p.name for p in (tmp_path / "results" / "APP-002").iterdir()] == ["run-1.json"]


async def test_service_unwritable_results_dir_fails_the_run(tmp_path):
    (tmp_path / "results").write_text("a file where the results directory should be")

    with pytest.raises(OSError):
        await process(tmp_path)


async def test_service_technical_failure_writes_no_result(tmp_path):
    await _stop_at_risk_scoring(tmp_path)

    assert not (tmp_path / "results" / "APP-002" / "run-1.json").exists()


# Run identity: a fresh run never reuses a thread or runs under another case's ID


async def test_service_reused_run_id_is_rejected(tmp_path):
    await process(tmp_path)

    with pytest.raises(RunAlreadyExistsError):
        await process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION)


async def test_service_reused_run_id_runs_no_agent(tmp_path):
    await process(tmp_path)
    scripted = model(*FULL_RUN)

    await error_from(process(tmp_path, scripted))

    assert scripted.prompts == []


async def test_service_reused_run_id_keeps_the_first_result(tmp_path):
    first = await process(tmp_path)
    await error_from(process(tmp_path, model(), raw_application=INCOMPLETE_APPLICATION))

    saved = (tmp_path / "results" / "APP-002" / "run-1.json").read_text()

    assert RunResult.model_validate_json(saved) == first


async def test_service_concurrent_starts_of_one_run_id_run_it_once(tmp_path):
    # Both pass the checkpoint check before either writes one, unless the thread is claimed.
    outcomes = await asyncio.gather(
        process(tmp_path, model(*FULL_RUN, delay_s=0.05)),
        process(tmp_path, model(*FULL_RUN, delay_s=0.05)),
        return_exceptions=True,
    )

    assert sorted(type(outcome).__name__ for outcome in outcomes) == [
        RunInProgressError.__name__,
        RunResult.__name__,
    ]


async def test_service_application_for_another_case_is_rejected(tmp_path):
    with pytest.raises(CaseIdMismatchError):
        await process(tmp_path, raw_application=MISMATCHED_APPLICATION)


async def test_service_application_for_another_case_runs_no_agent(tmp_path):
    scripted = model(*FULL_RUN)

    await error_from(process(tmp_path, scripted, raw_application=MISMATCHED_APPLICATION))

    assert scripted.prompts == []


async def test_service_application_for_another_case_writes_no_result(tmp_path):
    await error_from(process(tmp_path, raw_application=MISMATCHED_APPLICATION))

    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    "raw_application",
    [
        {key: value for key, value in RAW_APPLICATION.items() if key != "case_id"},
        {**RAW_APPLICATION, "case_id": "   "},
        {**RAW_APPLICATION, "case_id": 2},
    ],
    ids=["missing", "blank", "not_text"],
)
async def test_service_application_without_a_valid_case_id_escalates_as_incomplete(
    tmp_path, raw_application
):
    result = await process(tmp_path, model(), raw_application=raw_application)

    assert result.escalation_reason == "ESC_INCOMPLETE_APPLICATION"


# Case isolation: two runs of one case share nothing


async def test_service_two_runs_of_one_case_use_separate_threads(tmp_path):
    first = await process(tmp_path, run_id="run-1")
    second = await process(tmp_path, run_id="run-2")

    assert first.thread_id != second.thread_id


async def test_service_two_runs_of_one_case_keep_separate_result_files(tmp_path):
    await process(tmp_path, run_id="run-1")
    await process(tmp_path, run_id="run-2")

    assert sorted(p.name for p in (tmp_path / "results" / "APP-002").iterdir()) == [
        "run-1.json",
        "run-2.json",
    ]


async def test_service_second_run_inherits_nothing_from_an_escalated_first(tmp_path):
    await process(tmp_path, model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), run_id="run-1")

    second = await process(tmp_path, run_id="run-2")

    assert (second.status, second.failure) == ("decided", None)


# Checkpoint recovery (PLAN.md Section 3): resume a stopped run on its own thread


async def test_service_stopped_run_resumes_to_a_final_decision(tmp_path):
    await _stop_at_risk_scoring(tmp_path)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.final_recommendation.decision == "refer"


async def test_service_resumed_run_does_not_rerun_finished_stages(tmp_path):
    # Intake and enrichment finished before the stop; only risk scoring and recommendation run.
    await _stop_at_risk_scoring(tmp_path)
    scripted = model(SCORING_OK, MEMO_OK)

    await _resume(tmp_path, scripted)

    assert len(scripted.prompts) == 2


async def test_service_resumed_run_keeps_its_run_id(tmp_path):
    await _stop_at_risk_scoring(tmp_path)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.thread_id == "APP-002:run-1"


async def test_service_resumed_run_writes_its_result_file(tmp_path):
    await _stop_at_risk_scoring(tmp_path)

    await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert (tmp_path / "results" / "APP-002" / "run-1.json").exists()


async def test_service_resume_under_another_policy_is_rejected(tmp_path, other_policy):
    await _stop_at_risk_scoring(tmp_path)

    with pytest.raises(PolicyMismatchError):
        await _resume(tmp_path, model(SCORING_OK, MEMO_OK), policy=other_policy)


async def test_service_resume_under_another_policy_says_to_start_a_new_run(tmp_path, other_policy):
    await _stop_at_risk_scoring(tmp_path)

    error = await error_from(_resume(tmp_path, model(SCORING_OK, MEMO_OK), policy=other_policy))

    assert "start a new run of the case" in str(error)


async def test_service_resume_under_another_policy_runs_no_agent(tmp_path, other_policy):
    await _stop_at_risk_scoring(tmp_path)
    scripted = model(SCORING_OK, MEMO_OK)

    await error_from(_resume(tmp_path, scripted, policy=other_policy))

    assert scripted.prompts == []


async def test_service_resumed_run_keeps_its_original_start_time(tmp_path):
    attempts = []
    await _stop_slowly_at_risk_scoring(tmp_path, attempts)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.started_at <= attempts[0].started_at


async def test_service_resumed_run_duration_includes_the_time_before_it_stopped(tmp_path):
    # Three calls of 0.1 s ran before the stop; the resumed part alone takes milliseconds.
    await _stop_slowly_at_risk_scoring(tmp_path)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.duration_ms >= 300


async def test_service_resumed_run_duration_excludes_the_wait_before_the_resume(tmp_path):
    await _stop_at_risk_scoring(tmp_path)
    await asyncio.sleep(0.5)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.duration_ms < 500


async def test_service_run_recovered_after_two_failed_invocations_excludes_the_waits(tmp_path):
    await _stop_at_risk_scoring(tmp_path)
    await asyncio.sleep(0.4)
    await _fail_a_resume(tmp_path)
    await asyncio.sleep(0.4)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.duration_ms < 400


async def test_service_run_recovered_after_two_failed_invocations_counts_each_ones_time(
    tmp_path,
):
    # 0.3 s in the first invocation and 0.2 s in the failed resume; the last takes milliseconds.
    await _stop_slowly_at_risk_scoring(tmp_path)
    await _fail_a_resume(tmp_path, delay_s=0.2)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK))

    assert result.duration_ms >= 500


async def test_service_run_resumed_after_a_crash_counts_the_resumed_stages_time(tmp_path):
    # 0.2 s before the crash, then 0.15 s in each resumed stage: at least 500 ms. Without a
    # checkpoint at the resume's start, its first stage would be lost, leaving about 350 ms.
    await _crash_during_risk_scoring(tmp_path)

    result = await _resume(tmp_path, model(SCORING_OK, MEMO_OK, delay_s=0.15))

    assert result.duration_ms >= 500


async def test_service_resume_of_a_run_without_a_policy_hash_is_rejected_as_legacy(tmp_path):
    # Its policy can't be verified, so it isn't reported as a policy change.
    await _stop_legacy_run_at_risk_scoring(tmp_path)

    with pytest.raises(LegacyCheckpointError):
        await _resume(tmp_path, model(SCORING_OK, MEMO_OK))


async def test_service_resume_of_a_run_without_a_policy_hash_runs_no_agent(tmp_path):
    await _stop_legacy_run_at_risk_scoring(tmp_path)
    scripted = model(SCORING_OK, MEMO_OK)

    await error_from(_resume(tmp_path, scripted))

    assert scripted.prompts == []


async def test_service_concurrent_resumes_of_one_run_finish_it_once(tmp_path):
    await _stop_at_risk_scoring(tmp_path)

    outcomes = await asyncio.gather(
        _resume(tmp_path, model(SCORING_OK, MEMO_OK, delay_s=0.05)),
        _resume(tmp_path, model(SCORING_OK, MEMO_OK, delay_s=0.05)),
        return_exceptions=True,
    )

    assert sorted(type(outcome).__name__ for outcome in outcomes) == [
        RunInProgressError.__name__,
        RunResult.__name__,
    ]


# Result recovery: a run that decided but couldn't save its result


async def test_service_finished_run_without_a_result_file_recovers_its_decision(tmp_path):
    await _finish_without_a_result_file(tmp_path)

    result = await _resume(tmp_path, model())

    assert result.final_recommendation.decision == "refer"


async def test_service_recovering_a_result_runs_no_agent(tmp_path):
    await _finish_without_a_result_file(tmp_path)
    scripted = model()

    await _resume(tmp_path, scripted)

    assert scripted.prompts == []


async def test_service_recovered_result_is_saved(tmp_path):
    await _finish_without_a_result_file(tmp_path)

    result = await _resume(tmp_path, model())

    saved = (tmp_path / "results" / "APP-002" / "run-1.json").read_text()
    assert RunResult.model_validate_json(saved) == result


async def test_service_recovered_result_keeps_the_original_start_time(tmp_path):
    await _finish_without_a_result_file(tmp_path)
    recovery_started = datetime.now(UTC)

    result = await _resume(tmp_path, model())

    assert result.started_at < recovery_started


@pytest.mark.parametrize(
    "scripted, raw_application",
    [(None, RAW_APPLICATION), (model(), INCOMPLETE_APPLICATION)],
    ids=["decided", "escalated"],
)
async def test_service_finished_run_cannot_be_resumed(tmp_path, scripted, raw_application):
    # Its result file exists: resuming would run its last stages again and could overwrite it.
    await process(tmp_path, scripted, raw_application=raw_application)

    with pytest.raises(RunNotResumableError):
        await _resume(tmp_path, model(*FULL_RUN))


async def test_service_unknown_run_cannot_be_resumed(tmp_path):
    with pytest.raises(RunNotResumableError):
        await _resume(tmp_path, model(*FULL_RUN), run_id="never-ran")
