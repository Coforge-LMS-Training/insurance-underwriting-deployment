"""The LangGraph pipeline with fakes: agent handoffs, routing, failures, checkpoints."""

import pytest
from pydantic import BaseModel

from tests.integration.cases import (
    BAD_OUTPUT,
    COOKING_FIRE,
    DUCT_FIRE,
    ENRICHMENT_OK,
    FAST_RETRY,
    FULL_RUN,
    INTAKE_OK,
    MEMO_NAMES_A_DECISION,
    MEMO_OK,
    NO_CLAIMS_HISTORY,
    RAW_APPLICATION,
    RECORDS,
    SCORING_OK,
    config,
    dependencies,
    model,
    run,
    state,
)
from underwriting.errors import ModelRequestError, ModelUnavailableError
from underwriting.graph import build_graph, checkpoint_serializer, open_checkpointer
from underwriting.schemas import ClaimFinding, EnrichmentReasoning, StageFailure

# APP-002 declares solid-fuel cooking, so a wood-burning-oven contradiction fails its
# precondition and is discarded; the discarded finding still names CLM-002-01.
AGREEING_OVEN = ClaimFinding(
    category="claim_contradicts_cooking_type",
    quote="wood-burning oven",
    field="solid_fuel_cooking",
    implied_value=True,
    claim_id="CLM-002-01",
)

# Handoff: intake -> enrichment


async def test_graph_valid_application_reaches_enrichment():
    final = await run()

    assert final["enrichment_data"].property_record.record_id == "PROP-BUS-002"


async def test_graph_enrichment_receives_the_validated_application():
    final = await run()

    assert final["enrichment_data"].claims_in_lookback == [DUCT_FIRE]


async def test_graph_valid_application_calls_each_agent_once():
    scripted = model(*FULL_RUN)

    await run(scripted)

    assert len(scripted.prompts) == 4


# Handoff: enrichment -> risk scoring


async def test_graph_complete_records_reach_risk_scoring():
    # APP-002: liquor 5, solid fuel 10, hood 15, no sprinklers 5, a cooking fire 20.
    final = await run()

    assert (final["risk_assessment"].score_min, final["risk_assessment"].score_max) == (55, 55)


async def test_graph_risk_scoring_classifies_the_claim_enrichment_found():
    final = await run()

    assert final["risk_assessment"].classifications == [COOKING_FIRE]


async def test_graph_missing_record_skips_risk_scoring():
    final = await run(model(INTAKE_OK), records=NO_CLAIMS_HISTORY)

    assert final.get("risk_assessment") is None


async def test_graph_transient_risk_scoring_failure_recovers():
    final = await run(model(INTAKE_OK, ENRICHMENT_OK, BAD_OUTPUT, SCORING_OK, MEMO_OK))

    assert final["risk_assessment"].score_min == 55


# Handoff: risk scoring -> recommendation


async def test_graph_scored_case_reaches_recommendation():
    # APP-002 scores 55, inside the refer band (31 to 60).
    final = await run()

    assert final["proposed_recommendation"].decision == "refer"


async def test_graph_recommendation_cites_the_rules_risk_scoring_fired():
    # Highest points first; rules with equal points keep their policy order.
    final = await run()

    assert final["proposed_recommendation"].reason_codes == [
        "PRIOR_LOSSES",
        "HOOD_MAINTENANCE",
        "SOLID_FUEL_COOKING",
        "LIQUOR_SHARE",
        "PROPERTY_PROTECTION",
    ]


async def test_graph_enrichment_referral_trigger_reaches_recommendation():
    # The applicant declares no claims, but the loss history holds CLM-002-01.
    final = await run(raw_application={**RAW_APPLICATION, "prior_claims_last_3_years": 0})

    assert "RT_RECORDS_DISCREPANCY" in final["proposed_recommendation"].reason_codes


@pytest.mark.parametrize(
    "memo_failure",
    [BAD_OUTPUT, MEMO_NAMES_A_DECISION],
    ids=["invalid_output", "memo_names_a_decision"],
)
async def test_graph_transient_recommendation_failure_recovers(memo_failure):
    final = await run(model(INTAKE_OK, ENRICHMENT_OK, SCORING_OK, memo_failure, MEMO_OK))

    assert final["proposed_recommendation"].headline == f"Refer: {MEMO_OK.summary}"


@pytest.mark.parametrize(
    "raw_application, records, scripted",
    [
        ({**RAW_APPLICATION, "locations": None}, RECORDS, model()),
        (RAW_APPLICATION, NO_CLAIMS_HISTORY, model(INTAKE_OK)),
        (RAW_APPLICATION, RECORDS, model(INTAKE_OK, ENRICHMENT_OK, *[BAD_OUTPUT] * 3)),
    ],
    ids=["incomplete_application", "missing_records", "risk_scoring_failure"],
)
async def test_graph_escalated_case_gets_no_recommendation(raw_application, records, scripted):
    # Escalated cases go to human review and never receive a decision.
    final = await run(scripted, raw_application=raw_application, records=records)

    assert final.get("proposed_recommendation") is None


# Guardrail: the proposal becomes final, or a referral if it breaks the policy


async def test_graph_guardrail_finalizes_a_consistent_proposal():
    final = await run()

    assert final["final_recommendation"].decision == "refer"


async def test_graph_guardrail_finds_nothing_in_a_consistent_proposal():
    final = await run()

    assert final["final_recommendation"].guardrail_findings == []


async def test_graph_finalized_case_has_status_decided():
    final = await run()

    assert final["status"] == "decided"


@pytest.mark.parametrize(
    "raw_application, records, scripted",
    [
        ({**RAW_APPLICATION, "locations": None}, RECORDS, model()),
        (RAW_APPLICATION, NO_CLAIMS_HISTORY, model(INTAKE_OK)),
        (
            RAW_APPLICATION,
            RECORDS,
            model(INTAKE_OK, ENRICHMENT_OK, SCORING_OK, *[BAD_OUTPUT] * 3),
        ),
    ],
    ids=["incomplete_application", "missing_records", "recommendation_failure"],
)
async def test_graph_escalated_case_gets_no_final_recommendation(
    raw_application, records, scripted
):
    final = await run(scripted, raw_application=raw_application, records=records)

    assert final.get("final_recommendation") is None


# Business routing


async def test_graph_invalid_application_escalates_as_incomplete():
    final = await run(raw_application={**RAW_APPLICATION, "locations": None})

    assert final["escalation_reason"] == "ESC_INCOMPLETE_APPLICATION"


async def test_graph_invalid_application_skips_enrichment():
    final = await run(raw_application={**RAW_APPLICATION, "locations": None})

    assert final.get("enrichment_data") is None


async def test_graph_missing_record_escalates_as_missing_records():
    final = await run(model(INTAKE_OK), records=NO_CLAIMS_HISTORY)

    assert final["escalation_reason"] == "ESC_MISSING_RECORDS"


@pytest.mark.parametrize(
    "raw_application, records, scripted",
    [
        ({**RAW_APPLICATION, "locations": None}, RECORDS, model()),
        (RAW_APPLICATION, NO_CLAIMS_HISTORY, model(INTAKE_OK)),
    ],
    ids=["incomplete_application", "missing_records"],
)
async def test_graph_business_escalation_sets_status_escalated(raw_application, records, scripted):
    final = await run(scripted, raw_application=raw_application, records=records)

    assert final["status"] == "escalated"


# Operational failures (PLAN.md Section 8)


@pytest.mark.parametrize(
    "error",
    [BAD_OUTPUT, ModelUnavailableError("overloaded")],
    ids=["invalid_output", "model_unavailable"],
)
async def test_graph_transient_intake_failure_recovers(error):
    final = await run(model(error, *FULL_RUN))

    assert final["enrichment_data"].missing_sources == []


@pytest.mark.parametrize(
    "outcomes, stage",
    [
        ((BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), "intake"),
        ((INTAKE_OK, BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), "enrichment"),
        ((INTAKE_OK, ENRICHMENT_OK, BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), "risk_scoring"),
        ((INTAKE_OK, ENRICHMENT_OK, SCORING_OK, *[BAD_OUTPUT] * 3), "recommendation"),
    ],
    ids=["intake", "enrichment", "risk_scoring", "recommendation"],
)
async def test_graph_persistent_failure_records_the_failed_stage(outcomes, stage):
    final = await run(model(*outcomes))

    assert final["failure"] == StageFailure(
        stage=stage, error_type="StructuredOutputError", message="bad output"
    )


async def test_graph_persistent_failure_escalates_as_stage_failure():
    final = await run(model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final["escalation_reason"] == "ESC_STAGE_FAILURE"


async def test_graph_persistent_failure_sets_status_escalated():
    final = await run(model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final["status"] == "escalated"


async def test_graph_persistent_intake_failure_skips_enrichment():
    final = await run(model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final.get("enrichment_data") is None


async def test_graph_persistent_failure_stops_after_three_attempts():
    scripted = model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT)

    await run(scripted)

    assert len(scripted.prompts) == 3


async def test_graph_rejected_request_is_reraised_not_escalated():
    # A bad key or deployment is a technical failure, never an underwriting escalation.
    with pytest.raises(ModelRequestError):
        await run(model(ModelRequestError("unknown deployment")))


async def test_graph_rejected_request_is_not_retried():
    scripted = model(ModelRequestError("unknown deployment"))

    with pytest.raises(ModelRequestError):
        await run(scripted)

    assert len(scripted.prompts) == 1


# Checkpoints


@pytest.mark.parametrize(
    "field",
    ["enrichment_data", "risk_assessment", "proposed_recommendation", "final_recommendation"],
)
async def test_graph_checkpoint_reads_back_typed_agent_output(tmp_path, field):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        final = await graph.ainvoke(
            state(),
            config(),
            context=dependencies(),
        )
        snapshot = await graph.aget_state(config())

    assert snapshot.values[field] == final[field]


async def test_graph_checkpoint_keeps_the_claim_id_of_a_discarded_enrichment_finding(tmp_path):
    scripted = model(INTAKE_OK, EnrichmentReasoning(findings=[AGREEING_OVEN]), SCORING_OK, MEMO_OK)
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        await graph.ainvoke(state(), config(), context=dependencies(scripted))

        snapshot = await graph.aget_state(config())

    discarded = snapshot.values["enrichment_data"].discarded_findings
    assert [d.finding.claim_id for d in discarded] == ["CLM-002-01"]


class _Unlisted(BaseModel):
    value: int


def test_checkpoint_serializer_does_not_rebuild_unlisted_type():
    # Rebuilding any type named in the database would let whoever can write to it choose
    # which code runs on load.
    serializer = checkpoint_serializer()

    loaded = serializer.loads_typed(serializer.dumps_typed(_Unlisted(value=1)))

    assert not isinstance(loaded, _Unlisted)
