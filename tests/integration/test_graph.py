"""The LangGraph pipeline with fakes: intake-enrichment handoff, routing, failures, checkpoints."""

import pytest
from pydantic import BaseModel

from tests.fakes import ScriptedAdapter
from underwriting.graph import Dependencies, build_graph, checkpoint_serializer, open_checkpointer
from underwriting.policy import load_policy
from underwriting.providers import ExternalRecords
from underwriting.resilience import (
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    build_retry_policy,
)
from underwriting.schemas import (
    Claim,
    ClaimsHistory,
    EnrichmentReasoning,
    IntakeReasoning,
    PropertyRecord,
    StageFailure,
)

POLICY = load_policy()
# The real predicate and attempt limit, without the backoff waits.
FAST_RETRY = build_retry_policy(initial_interval=0, jitter=False)
# The DOMAIN.md Section 7 application (APP-002), as submitted.
RAW_APPLICATION = {
    "case_id": "APP-002",
    "submitted_on": "2026-12-01",
    "business_id": "BUS-002",
    "business_name": "Ember & Oak Trattoria",
    "business_class": "full_service_restaurant",
    "locations": 1,
    "annual_revenue": 1200000,
    "years_in_business": 5,
    "alcohol_sales_pct": 22,
    "property_coverage_requested": 250000,
    "liability_coverage_requested": 1000000,
    "solid_fuel_cooking": True,
    "high_volume_cooking": False,
    "fire_suppression_present": True,
    "hood_cleaning_interval_months": 6,
    "prior_claims_last_3_years": 1,
    "business_description": (
        "Full-service Italian restaurant specializing in wood-fired pizzas, "
        "with a beer and wine bar. Kitchen open until 11pm."
    ),
}
DUCT_FIRE = Claim(
    claim_id="CLM-002-01",
    date_of_loss="2025-08-14",
    cause_code="FIRE-OTHER",
    description="Fire started in the exhaust duct serving the wood-burning oven.",
)
RECORDS = ExternalRecords(
    property_records={"BUS-002": PropertyRecord(record_id="PROP-BUS-002", sprinklered=False)},
    claims_history={"BUS-002": ClaimsHistory(record_id="LOSS-BUS-002", claims=[DUCT_FIRE])},
)
NO_CLAIMS_HISTORY = RECORDS.model_copy(update={"claims_history": {}})
INTAKE_OK = IntakeReasoning(
    business_summary="Italian restaurant with a wood-fired oven.", findings=[]
)
ENRICHMENT_OK = EnrichmentReasoning(findings=[])
BAD_OUTPUT = StructuredOutputError("bad output")


def _model(*outcomes: BaseModel | Exception) -> ScriptedAdapter:
    return ScriptedAdapter("opus", list(outcomes))


def _state(raw_application: dict = RAW_APPLICATION) -> dict:
    return {
        "case_id": "APP-002",
        "run_id": "run-1",
        "policy_version": POLICY.policy_version,
        "raw_application": raw_application,
    }


def _config(run_id: str = "run-1") -> dict:
    return {"configurable": {"thread_id": f"APP-002:{run_id}"}}


async def _run(
    model: ScriptedAdapter | None = None,
    *,
    raw_application: dict = RAW_APPLICATION,
    records: ExternalRecords = RECORDS,
) -> dict:
    graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5)
    return await graph.ainvoke(
        _state(raw_application),
        _config(),
        context=Dependencies(
            policy=POLICY, model=model or _model(INTAKE_OK, ENRICHMENT_OK), records=records
        ),
    )


# Handoff: intake -> enrichment


async def test_graph_valid_application_reaches_enrichment():
    final = await _run()

    assert final["enrichment_data"].property_record.record_id == "PROP-BUS-002"


async def test_graph_enrichment_receives_the_validated_application():
    final = await _run()

    assert final["enrichment_data"].claims_in_lookback == [DUCT_FIRE]


async def test_graph_valid_application_calls_intake_then_enrichment():
    model = _model(INTAKE_OK, ENRICHMENT_OK)

    await _run(model)

    assert len(model.prompts) == 2


# Business routing


async def test_graph_invalid_application_escalates_as_incomplete():
    final = await _run(raw_application={**RAW_APPLICATION, "locations": None})

    assert final["escalation_reason"] == "ESC_INCOMPLETE_APPLICATION"


async def test_graph_invalid_application_skips_enrichment():
    final = await _run(raw_application={**RAW_APPLICATION, "locations": None})

    assert final.get("enrichment_data") is None


async def test_graph_missing_record_escalates_as_missing_records():
    final = await _run(_model(INTAKE_OK), records=NO_CLAIMS_HISTORY)

    assert final["escalation_reason"] == "ESC_MISSING_RECORDS"


@pytest.mark.parametrize(
    "raw_application, records, model",
    [
        ({**RAW_APPLICATION, "locations": None}, RECORDS, _model()),
        (RAW_APPLICATION, NO_CLAIMS_HISTORY, _model(INTAKE_OK)),
    ],
    ids=["incomplete_application", "missing_records"],
)
async def test_graph_business_escalation_sets_status_escalated(raw_application, records, model):
    final = await _run(model, raw_application=raw_application, records=records)

    assert final["status"] == "escalated"


# Operational failures (PLAN.md Section 8)


@pytest.mark.parametrize(
    "error",
    [BAD_OUTPUT, ModelUnavailableError("overloaded")],
    ids=["invalid_output", "model_unavailable"],
)
async def test_graph_transient_intake_failure_recovers(error):
    final = await _run(_model(error, INTAKE_OK, ENRICHMENT_OK))

    assert final["enrichment_data"].missing_sources == []


@pytest.mark.parametrize(
    "outcomes, stage",
    [
        ((BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), "intake"),
        ((INTAKE_OK, BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT), "enrichment"),
    ],
    ids=["intake", "enrichment"],
)
async def test_graph_persistent_failure_records_the_failed_stage(outcomes, stage):
    final = await _run(_model(*outcomes))

    assert final["failure"] == StageFailure(
        stage=stage, error_type="StructuredOutputError", message="bad output"
    )


async def test_graph_persistent_failure_escalates_as_stage_failure():
    final = await _run(_model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final["escalation_reason"] == "ESC_STAGE_FAILURE"


async def test_graph_persistent_failure_sets_status_escalated():
    final = await _run(_model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final["status"] == "escalated"


async def test_graph_persistent_intake_failure_skips_enrichment():
    final = await _run(_model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert final.get("enrichment_data") is None


async def test_graph_persistent_failure_stops_after_three_attempts():
    model = _model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT)

    await _run(model)

    assert len(model.prompts) == 3


async def test_graph_rejected_request_is_reraised_not_escalated():
    # A bad key or deployment is a technical failure, never an underwriting escalation.
    with pytest.raises(ModelRequestError):
        await _run(_model(ModelRequestError("unknown deployment")))


async def test_graph_rejected_request_is_not_retried():
    model = _model(ModelRequestError("unknown deployment"))

    with pytest.raises(ModelRequestError):
        await _run(model)

    assert len(model.prompts) == 1


# Checkpoints


async def test_graph_checkpoint_reads_back_typed_enrichment_data(tmp_path):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        final = await graph.ainvoke(
            _state(),
            _config(),
            context=Dependencies(
                policy=POLICY, model=_model(INTAKE_OK, ENRICHMENT_OK), records=RECORDS
            ),
        )
        snapshot = await graph.aget_state(_config())

    assert snapshot.values["enrichment_data"] == final["enrichment_data"]


class _Unlisted(BaseModel):
    value: int


def test_checkpoint_serializer_does_not_rebuild_unlisted_type():
    # Rebuilding any type named in the database would let whoever can write to it choose
    # which code runs on load.
    serializer = checkpoint_serializer()

    loaded = serializer.loads_typed(serializer.dumps_typed(_Unlisted(value=1)))

    assert not isinstance(loaded, _Unlisted)
