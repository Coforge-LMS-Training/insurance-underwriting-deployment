"""The failure demonstration (PLAN.md Phase 5): APP-002's risk scoring call times out on purpose.

Transient: two injected timeouts, then risk scoring succeeds and the case is referred.
Persistent: every attempt times out, so after three attempts the case escalates for human
review and no recommendation is produced.
"""

import pytest

from tests.integration.cases import ENRICHMENT_OK, FULL_RUN, INTAKE_OK, model, process
from underwriting.models.faults import FaultInjectingAdapter
from underwriting.schemas import ScoringReasoning


def _stages(attempts) -> list[tuple[str, str]]:
    return [(attempt.stage, attempt.status) for attempt in attempts]


@pytest.fixture
async def transient_run(tmp_path):
    attempts = []
    faulty = FaultInjectingAdapter(model(*FULL_RUN), ScoringReasoning, failures=2)

    result = await process(tmp_path, faulty, attempts=attempts)

    return result, attempts


@pytest.fixture
async def persistent_run(tmp_path):
    attempts = []
    # Intake and enrichment answer; risk scoring is faulted and recommendation must never run.
    scripted = model(INTAKE_OK, ENRICHMENT_OK)
    faulty = FaultInjectingAdapter(scripted, ScoringReasoning, failures=None)

    result = await process(tmp_path, faulty, attempts=attempts)

    return result, attempts, scripted, tmp_path


# Transient fault: retried, then recovers


async def test_fault_transient_risk_scoring_timeout_recovers_to_refer(transient_run):
    result, _ = transient_run

    assert result.final_recommendation.decision == "refer"


async def test_fault_transient_risk_scoring_fails_twice_then_succeeds(transient_run):
    _, attempts = transient_run

    assert _stages(attempts) == [
        ("intake", "success"),
        ("enrichment", "success"),
        ("risk_scoring", "error"),
        ("risk_scoring", "error"),
        ("risk_scoring", "success"),
        ("recommendation", "success"),
    ]


async def test_fault_transient_failed_attempts_record_the_injected_timeout(transient_run):
    _, attempts = transient_run

    assert [a.error_type for a in attempts if a.status == "error"] == [
        "InjectedTimeout",
        "InjectedTimeout",
    ]


# Persistent fault: retried, then escalated for human review


async def test_fault_persistent_risk_scoring_timeout_escalates_for_human_review(persistent_run):
    result, *_ = persistent_run

    assert (result.status, result.escalation_reason) == ("escalated", "ESC_STAGE_FAILURE")


async def test_fault_persistent_failure_names_risk_scoring_and_the_injected_timeout(
    persistent_run,
):
    result, *_ = persistent_run

    assert (result.failure.stage, result.failure.error_type) == ("risk_scoring", "InjectedTimeout")


async def test_fault_persistent_risk_scoring_is_attempted_three_times(persistent_run):
    _, attempts, *_ = persistent_run

    assert _stages(attempts) == [
        ("intake", "success"),
        ("enrichment", "success"),
        ("risk_scoring", "error"),
        ("risk_scoring", "error"),
        ("risk_scoring", "error"),
    ]


async def test_fault_persistent_recommendation_never_runs(persistent_run):
    # Only intake and enrichment reached the model: no recommendation call was made.
    _, _, scripted, _ = persistent_run

    assert len(scripted.prompts) == 2


async def test_fault_persistent_produces_no_recommendation(persistent_run):
    result, *_ = persistent_run

    assert (result.risk_assessment, result.final_recommendation) == (None, None)


async def test_fault_persistent_run_saves_its_escalated_result(persistent_run):
    # The process doesn't crash: the escalation is a saved result, not an exception.
    result, _, _, tmp_path = persistent_run

    assert (tmp_path / "results" / "APP-002" / f"{result.run_id}.json").exists()
