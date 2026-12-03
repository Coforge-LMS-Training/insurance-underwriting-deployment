"""The LangGraph pipeline with fakes: intake-enrichment handoff, routing, failures, checkpoints."""

import pytest
from pydantic import BaseModel

from tests.integration.cases import (
    BAD_OUTPUT,
    DUCT_FIRE,
    ENRICHMENT_OK,
    FAST_RETRY,
    INTAKE_OK,
    NO_CLAIMS_HISTORY,
    RAW_APPLICATION,
    RECORDS,
    config,
    dependencies,
    model,
    run,
    state,
)
from underwriting.graph import build_graph, checkpoint_serializer, open_checkpointer
from underwriting.resilience import ModelRequestError, ModelUnavailableError
from underwriting.schemas import StageFailure

# Handoff: intake -> enrichment


async def test_graph_valid_application_reaches_enrichment():
    final = await run()

    assert final["enrichment_data"].property_record.record_id == "PROP-BUS-002"


async def test_graph_enrichment_receives_the_validated_application():
    final = await run()

    assert final["enrichment_data"].claims_in_lookback == [DUCT_FIRE]


async def test_graph_valid_application_calls_intake_then_enrichment():
    scripted = model(INTAKE_OK, ENRICHMENT_OK)

    await run(scripted)

    assert len(scripted.prompts) == 2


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
    final = await run(model(error, INTAKE_OK, ENRICHMENT_OK))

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


async def test_graph_checkpoint_reads_back_typed_enrichment_data(tmp_path):
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer)
        final = await graph.ainvoke(
            state(),
            config(),
            context=dependencies(),
        )
        snapshot = await graph.aget_state(config())

    assert snapshot.values["enrichment_data"] == final["enrichment_data"]


class _Unlisted(BaseModel):
    value: int


def test_checkpoint_serializer_does_not_rebuild_unlisted_type():
    # Rebuilding any type named in the database would let whoever can write to it choose
    # which code runs on load.
    serializer = checkpoint_serializer()

    loaded = serializer.loads_typed(serializer.dumps_typed(_Unlisted(value=1)))

    assert not isinstance(loaded, _Unlisted)
