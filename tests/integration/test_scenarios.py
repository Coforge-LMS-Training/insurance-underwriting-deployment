"""Runnable sample scenarios through the real service and graph, with scripted model replies.

Expected scores and outcomes below are derived from DOMAIN.md's rules, independently of the
fixture's expected_outcome. The model is faked; this tests the workflow, not model accuracy.
"""

import json
from pathlib import Path

import pytest
import pytest_asyncio

from tests.integration.cases import FAST_RETRY, model
from underwriting.agents.recommendation import PROMPT_VERSION
from underwriting.graph import Dependencies, build_graph, open_checkpointer
from underwriting.observability import Tracer
from underwriting.policy import load_policy
from underwriting.records import ExternalRecords, load_records
from underwriting.schemas import (
    ClaimClassification,
    ClaimFinding,
    EnrichmentReasoning,
    Finding,
    IntakeReasoning,
    Memo,
    MemoPoint,
    ScoringReasoning,
)
from underwriting.service import process_application

APPLICATIONS = Path(__file__).resolve().parents[2] / "data" / "applications.json"
REGRESSIONS = Path(__file__).with_name("scenario_regressions.json")
INTAKE = IntakeReasoning(business_summary="A restaurant with a commercial kitchen.", findings=[])
ENRICHMENT = EnrichmentReasoning(findings=[])
SCORING = ScoringReasoning(classifications=[], explanation="The policy rules determine the score.")

# Explicit expectations from DOMAIN.md: score ranges, decision precedence, and escalation.
EXPECTED = {
    "APP-005": ("decided", "refer", 30, 35, None),
    "APP-006": ("decided", "deny", 0, 0, None),
    "APP-007": ("escalated", None, None, None, "ESC_MISSING_RECORDS"),
    "APP-008": ("decided", "approve", 30, 30, None),
    "APP-009": ("decided", "refer", 30, 40, None),
    "APP-010": ("decided", "refer", 10, 10, None),
    "APP-011": ("decided", "refer", 30, 40, None),
    "APP-012": ("decided", "refer", 20, 20, None),
    "APP-013": ("decided", "deny", 0, 0, None),
    "APP-014": ("decided", "approve", 0, 0, None),
}


def _responses(case_id):
    """Script only facts the scenario supplies, including each uncertainty's exact source."""
    if case_id == "APP-007":
        return [INTAKE]
    points = {
        "APP-005": [
            MemoPoint(
                text="Confirm sprinklers for PROP-BUS-005.",
                codes=["UNC_SPRINKLER_STATUS"],
                source_ids=["PROP-BUS-005"],
            )
        ],
        "APP-006": [
            MemoPoint(
                text="The hood has no suppression.",
                codes=["KO_NO_FIRE_SUPPRESSION"],
                source_ids=[],
            )
        ],
        "APP-008": [
            MemoPoint(
                text="Two claims fall in the lookback.", codes=["PRIOR_LOSSES"], source_ids=[]
            )
        ],
        "APP-009": [
            MemoPoint(
                text="Confirm the cause of CLM-009-02.",
                codes=["UNC_CLAIM_CAUSE"],
                source_ids=["CLM-009-02"],
            )
        ],
        "APP-010": [
            MemoPoint(
                text="The loss history has an undeclared claim.",
                codes=["RT_RECORDS_DISCREPANCY"],
                source_ids=[],
            )
        ],
        "APP-011": [
            MemoPoint(
                text="Confirm the cause of CLM-011-02.",
                codes=["UNC_CLAIM_CAUSE"],
                source_ids=["CLM-011-02"],
            )
        ],
        "APP-012": [
            MemoPoint(
                text="Confirm when suppression was installed.",
                codes=["RT_RECORDS_DISCREPANCY"],
                source_ids=[],
            )
        ],
        "APP-013": [
            MemoPoint(
                text="Alcohol sales exceed 50%.", codes=["KO_ALCOHOL_OVER_50"], source_ids=[]
            ),
            MemoPoint(
                text="The business reports dancing.",
                codes=["RT_APPLICATION_INCONSISTENCY"],
                source_ids=[],
            ),
        ],
        "APP-014": [],
    }
    memo = Memo(summary="The recorded facts determine the outcome.", points=points[case_id])
    if case_id == "APP-011":
        ambiguous = ScoringReasoning(
            classifications=[
                ClaimClassification(claim_id="CLM-011-02", cooking_fire=None, quote=None)
            ],
            explanation="The origin of one fire is unresolved.",
        )
        return [INTAKE, ENRICHMENT, ambiguous, memo]
    if case_id == "APP-012":
        historical = EnrichmentReasoning(
            findings=[
                ClaimFinding(
                    category="claim_contradicts_fire_suppression",
                    quote="no automatic suppression system was installed over the cooking line",
                    field=None,
                    implied_value=None,
                    claim_id="CLM-012-01",
                )
            ]
        )
        return [INTAKE, historical, SCORING, memo]
    if case_id == "APP-013":
        dancing = IntakeReasoning(
            business_summary="A supper club with weekend dancing.",
            findings=[
                Finding(
                    category="dancing_entertainment",
                    quote="DJ with dancing on Saturday nights",
                    field=None,
                    implied_value=None,
                )
            ],
        )
        return [dancing, SCORING, memo]
    # Enrichment calls the model only when a lookback claim has a description.
    return [INTAKE, *([ENRICHMENT] if case_id in {"APP-008", "APP-010"} else []), SCORING, memo]


@pytest_asyncio.fixture
async def scenario(request, tmp_path):
    case_id = request.param if isinstance(request.param, str) else request.param[0]
    cases = json.loads(APPLICATIONS.read_text(encoding="utf-8"))["cases"]
    regressions = json.loads(REGRESSIONS.read_text(encoding="utf-8"))
    cases.update(regressions["cases"])
    records = load_records()
    test_records = ExternalRecords.model_validate_json(json.dumps(regressions["records"]))
    records = records.model_copy(
        update={
            "property_records": {**records.property_records, **test_records.property_records},
            "claims_history": {**records.claims_history, **test_records.claims_history},
        }
    )
    attempts = []
    responses = _responses(case_id)
    if not isinstance(request.param, str) and request.param[1] == "invented_quote":
        responses[-2] = ScoringReasoning(
            classifications=[
                ClaimClassification(
                    claim_id="CLM-011-02", cooking_fire=True, quote="the fryer caught fire"
                )
            ],
            explanation="The fire began at the fryer.",
        )
    deps = Dependencies(
        policy=load_policy(),
        model=model(*responses),
        records=records,
        tracer=Tracer(write=attempts.append),
        recommendation_prompt=PROMPT_VERSION,
    )
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        result = await process_application(
            case_id,
            cases[case_id]["application"],
            graph=graph,
            deps=deps,
            results_dir=tmp_path / "results",
            run_id="scenario-run",
        )
    return case_id, cases[case_id], result, attempts


def test_cli_sample_data_contains_exactly_eight_cases():
    cases = json.loads(APPLICATIONS.read_text(encoding="utf-8"))["cases"]

    assert set(cases) == {
        "APP-001",
        "APP-002",
        "APP-003",
        "APP-004",
        "APP-007",
        "APP-011",
        "APP-012",
        "APP-014",
    }


@pytest.mark.parametrize("scenario", list(EXPECTED), indirect=True)
async def test_scenarios_complete_with_domain_outcome_and_score(scenario):
    case_id, _, result, _ = scenario
    final = result.final_recommendation
    risk = result.risk_assessment

    assert (
        result.status,
        final.decision if final else None,
        risk.score_min if risk else None,
        risk.score_max if risk else None,
        result.escalation_reason,
    ) == EXPECTED[case_id]


@pytest.mark.parametrize("scenario", list(EXPECTED), indirect=True)
async def test_scenarios_document_the_same_domain_outcome_the_test_expects(scenario):
    case_id, case, _, _ = scenario
    expected = case["expected_outcome"]

    assert (
        expected["status"],
        expected.get("decision"),
        expected.get("score_min"),
        expected.get("score_max"),
        expected.get("escalation_reason"),
    ) == EXPECTED[case_id]


@pytest.mark.parametrize("scenario", list(EXPECTED), indirect=True)
async def test_scenarios_trace_every_stage_that_runs(scenario):
    case_id, _, _, attempts = scenario
    expected = ["intake", "enrichment"]
    if case_id != "APP-007":
        expected += ["risk_scoring", "recommendation"]

    assert [(a.stage, a.status) for a in attempts] == [(stage, "success") for stage in expected]


@pytest.mark.parametrize("scenario", ["APP-005"], indirect=True)
async def test_uncertain_sprinkler_status_is_named_in_the_referral(scenario):
    _, _, result, _ = scenario

    assert [
        (u.reason_code, u.source_id)
        for u in result.final_recommendation.recommendation.uncertainty_reasons
    ] == [("UNC_SPRINKLER_STATUS", "PROP-BUS-005")]


@pytest.mark.parametrize("scenario", ["APP-006"], indirect=True)
async def test_suppression_knockout_denies_even_at_zero_points(scenario):
    _, _, result, _ = scenario

    assert result.risk_assessment.knockouts == ["KO_NO_FIRE_SUPPRESSION"]


@pytest.mark.parametrize("scenario", ["APP-007"], indirect=True)
async def test_missing_claims_history_stops_before_scoring(scenario):
    _, _, result, attempts = scenario

    assert (
        result.risk_assessment,
        result.final_recommendation,
        attempts[-1].output["missing_sources"],
    ) == (
        None,
        None,
        ["claims_history"],
    )


@pytest.mark.parametrize("scenario", ["APP-008"], indirect=True)
async def test_lookback_counts_its_first_day_and_excludes_earlier_and_future_claims(scenario):
    _, _, _, attempts = scenario
    enrichment = next(a.output for a in attempts if a.stage == "enrichment")

    assert [claim["claim_id"] for claim in enrichment["claims_in_lookback"]] == [
        "CLM-008-01",
        "CLM-008-02",
    ]


@pytest.mark.parametrize("scenario", ["APP-009"], indirect=True)
async def test_unknown_fire_cause_names_the_specific_claim_in_the_referral(scenario):
    _, _, result, _ = scenario

    assert [
        (u.reason_code, u.source_id)
        for u in result.final_recommendation.recommendation.uncertainty_reasons
    ] == [("UNC_CLAIM_CAUSE", "CLM-009-02")]


@pytest.mark.parametrize("scenario", ["APP-010"], indirect=True)
async def test_undeclared_claim_refers_even_though_score_is_in_approve_band(scenario):
    _, _, result, _ = scenario

    assert "RT_RECORDS_DISCREPANCY" in result.final_recommendation.recommendation.reason_codes


@pytest.mark.parametrize("scenario", ["APP-011"], indirect=True)
async def test_ambiguous_fire_report_remains_unknown_when_model_cannot_determine_cause(scenario):
    _, _, result, _ = scenario

    assert [(u.reason_code, u.source_id) for u in result.risk_assessment.unknowns] == [
        ("UNC_CLAIM_CAUSE", "CLM-011-02")
    ]


@pytest.mark.parametrize("scenario", [("APP-011", "invented_quote")], indirect=True)
async def test_ambiguous_fire_stays_unknown_when_model_invents_supporting_quote(scenario):
    _, _, result, _ = scenario
    risk = result.risk_assessment

    assert (risk.score_min, risk.score_max, risk.classifications, risk.unknowns[0].source_id) == (
        30,
        40,
        [],
        "CLM-011-02",
    )


@pytest.mark.parametrize("scenario", ["APP-012"], indirect=True)
async def test_historical_suppression_discrepancy_reaches_the_referral(scenario):
    _, _, result, attempts = scenario
    enrichment = next(a.output for a in attempts if a.stage == "enrichment")

    assert (
        enrichment["findings"][0]["claim_id"],
        result.final_recommendation.decision,
        "RT_RECORDS_DISCREPANCY" in result.final_recommendation.recommendation.reason_codes,
    ) == ("CLM-012-01", "refer", True)


@pytest.mark.parametrize("scenario", ["APP-013"], indirect=True)
async def test_knockout_takes_precedence_over_dancing_referral_trigger(scenario):
    _, _, result, _ = scenario

    assert (
        result.final_recommendation.decision,
        result.risk_assessment.knockouts,
        "RT_APPLICATION_INCONSISTENCY" in result.final_recommendation.recommendation.reason_codes,
    ) == ("deny", ["KO_ALCOHOL_OVER_50"], True)


@pytest.mark.parametrize("scenario", ["APP-014"], indirect=True)
async def test_negated_activities_do_not_trigger_referral_when_model_reports_no_findings(scenario):
    _, _, result, attempts = scenario

    assert (
        attempts[0].output["validated_application"]["referral_triggers"],
        result.final_recommendation.decision,
    ) == ([], "approve")
