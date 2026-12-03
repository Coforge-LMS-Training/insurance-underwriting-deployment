"""Attempt records written as the graph runs: what each agent received and produced, and how."""

import json
from collections.abc import Mapping
from datetime import UTC
from typing import Any
from uuid import uuid4

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext

from tests.fakes import BilledFailure
from tests.integration.cases import (
    BAD_OUTPUT,
    FAST_RETRY,
    FULL_RUN,
    INTAKE_OK,
    RAW_APPLICATION,
    config,
    dependencies,
    model,
    process,
    run,
    state,
)
from underwriting.graph import build_graph
from underwriting.models import ModelUsage
from underwriting.observability import AttemptRecord, Tracer
from underwriting.resilience import ModelRequestError
from underwriting.schemas import Application
from underwriting.service import RunResult

USAGE = ModelUsage(model="opus", input_tokens=10, output_tokens=2)


async def _attempts(scripted=None, **options) -> list[AttemptRecord]:
    attempts: list[AttemptRecord] = []
    await run(scripted, attempts=attempts, **options)
    return attempts


def _stage(attempts: list[AttemptRecord], stage: str) -> list[AttemptRecord]:
    return [a for a in attempts if a.stage == stage]


# A successful run


async def test_tracing_records_one_attempt_per_agent_in_order():
    attempts = await _attempts()

    assert [a.stage for a in attempts] == [
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


async def test_tracing_record_identifies_case_run_and_thread():
    intake = (await _attempts())[0]

    assert (intake.case_id, intake.run_id, intake.thread_id) == (
        "APP-002",
        "run-1",
        "APP-002:run-1",
    )


async def test_tracing_intake_record_holds_what_intake_received():
    intake = (await _attempts())[0]

    assert intake.input == RAW_APPLICATION


async def test_tracing_enrichment_record_holds_what_enrichment_received():
    enrichment = (await _attempts())[1]

    assert enrichment.input == Application.model_validate(RAW_APPLICATION).model_dump(mode="json")


async def test_tracing_intake_record_holds_what_intake_produced():
    intake = (await _attempts())[0]

    assert intake.output["validated_application"]["business_summary"] == (
        INTAKE_OK.business_summary
    )


async def test_tracing_enrichment_record_holds_what_enrichment_produced():
    enrichment = (await _attempts())[1]

    assert enrichment.output["claims_in_lookback"][0]["claim_id"] == "CLM-002-01"


async def test_tracing_risk_scoring_record_receives_what_enrichment_produced():
    # The trace confirms the handoff: what enrichment returned is what risk scoring got.
    attempts = await _attempts()

    assert attempts[2].input["enrichment_data"] == attempts[1].output


async def test_tracing_risk_scoring_record_receives_the_validated_application():
    attempts = await _attempts()

    assert attempts[2].input["application"] == attempts[1].input


async def test_tracing_risk_scoring_record_holds_the_score():
    attempts = await _attempts()

    assert (attempts[2].output["score_min"], attempts[2].output["score_max"]) == (55, 55)


async def test_tracing_recommendation_record_receives_what_risk_scoring_produced():
    attempts = await _attempts()

    assert attempts[3].input["risk_assessment"] == attempts[2].output


async def test_tracing_recommendation_record_receives_what_enrichment_produced():
    attempts = await _attempts()

    assert attempts[3].input["enrichment_data"] == attempts[1].output


async def test_tracing_recommendation_record_receives_what_intake_validated():
    attempts = await _attempts()

    assert (
        attempts[3].input["validated_application"] == (attempts[0].output["validated_application"])
    )


async def test_tracing_recommendation_record_holds_the_decision():
    attempts = await _attempts()

    assert attempts[3].output["decision"] == "refer"


async def test_tracing_record_holds_model_usage():
    intake = (await _attempts())[0]

    assert intake.usage == [USAGE]


async def test_tracing_record_names_each_agents_prompt():
    attempts = await _attempts()

    assert {a.stage: a.prompt_version for a in attempts} == {
        "intake": "intake_v1",
        "enrichment": "enrichment_v2",
        "risk_scoring": "risk_scoring_v1",
        "recommendation": "recommendation_v1",
    }


async def test_tracing_successful_attempts_have_status_success():
    attempts = await _attempts()

    assert {a.status for a in attempts} == {"success"}


async def test_tracing_record_measures_duration():
    attempts = await _attempts(model(*FULL_RUN, delay_s=0.05))

    assert attempts[0].duration_ms >= 50


async def test_tracing_record_timestamps_are_utc():
    intake = (await _attempts())[0]

    assert intake.started_at.tzinfo == UTC


async def test_tracing_record_without_langfuse_has_no_trace_id():
    intake = (await _attempts())[0]

    assert intake.trace_id is None


async def test_tracing_escalated_case_records_only_the_agents_that_ran():
    attempts = await _attempts(model(), raw_application={**RAW_APPLICATION, "locations": None})

    assert [a.stage for a in attempts] == ["intake"]


# Failed attempts (PLAN.md Section 7)


async def test_tracing_failed_attempt_is_recorded_before_the_retry():
    attempts = await _attempts(model(BAD_OUTPUT, *FULL_RUN))

    assert [(a.attempt, a.status) for a in _stage(attempts, "intake")] == [
        (1, "error"),
        (2, "success"),
    ]


async def test_tracing_failed_attempt_records_the_error():
    attempts = await _attempts(model(BAD_OUTPUT, *FULL_RUN))

    assert (attempts[0].error_type, attempts[0].error_message, attempts[0].retryable) == (
        "StructuredOutputError",
        "bad output",
        True,
    )


async def test_tracing_failed_attempt_has_no_output():
    attempts = await _attempts(model(BAD_OUTPUT, *FULL_RUN))

    assert attempts[0].output is None


async def test_tracing_billed_failure_keeps_its_usage():
    # An invalid response is still billed, so its usage must be counted.
    attempts = await _attempts(model(BilledFailure(BAD_OUTPUT), *FULL_RUN))

    assert attempts[0].usage == [USAGE]


async def test_tracing_persistent_failure_records_every_attempt():
    attempts = await _attempts(model(BAD_OUTPUT, BAD_OUTPUT, BAD_OUTPUT))

    assert [(a.stage, a.attempt) for a in attempts] == [
        ("intake", 1),
        ("intake", 2),
        ("intake", 3),
    ]


async def test_tracing_rejected_request_is_recorded_as_not_retryable():
    attempts: list[AttemptRecord] = []

    with pytest.raises(ModelRequestError):
        await run(model(ModelRequestError("unknown deployment")), attempts=attempts)

    assert (attempts[0].status, attempts[0].retryable) == ("error", False)


# Node timeout: LangGraph cancels the attempt (PLAN.md Section 7)


async def test_tracing_timed_out_attempt_is_recorded_as_cancelled():
    scripted = model(INTAKE_OK, INTAKE_OK, INTAKE_OK, delay_s=1)

    attempts = await _attempts(scripted, node_timeout_s=0.05)

    assert [a.status for a in attempts] == ["cancelled", "cancelled", "cancelled"]


async def test_tracing_timed_out_attempt_has_no_usage():
    # The cancelled call reported no usage: its cost is unknown, not zero (PLAN.md Section 7).
    scripted = model(INTAKE_OK, INTAKE_OK, INTAKE_OK, delay_s=1)

    attempts = await _attempts(scripted, node_timeout_s=0.05)

    assert attempts[0].usage == []


async def test_graph_timed_out_stage_escalates_with_node_timeout():
    final = await run(model(INTAKE_OK, INTAKE_OK, INTAKE_OK, delay_s=1), node_timeout_s=0.05)

    assert final["failure"].error_type == "NodeTimeoutError"


# Langfuse: one trace per run, one agent observation per attempt. An in-memory exporter
# captures the real spans the Langfuse SDK would send, so these tests stay offline.


@pytest.fixture
def langfuse():
    exporter = InMemorySpanExporter()
    # A fresh key gets its own client resources, so spans don't leak between tests.
    client = Langfuse(
        public_key=f"pk-lf-{uuid4()}", secret_key="sk-lf-test", span_exporter=exporter
    )
    yield client, exporter
    client.shutdown()


async def _traced(langfuse, scripted=None) -> tuple[list[AttemptRecord], list[ReadableSpan]]:
    client, exporter = langfuse
    attempts: list[AttemptRecord] = []
    tracer = Tracer(write=attempts.append, langfuse=client)
    with tracer.trace_run("APP-002", "run-1", input=RAW_APPLICATION) as traced_run:
        final = await build_graph(retry_policy=FAST_RETRY, node_timeout_s=5).ainvoke(
            state(), config(), context=dependencies(scripted, tracer=tracer)
        )
        traced_run.output = final.get("risk_assessment")
    client.flush()
    return attempts, list(exporter.get_finished_spans())


def _attributes(span: ReadableSpan) -> Mapping[str, Any]:
    # OpenTelemetry types attributes as optional; every Langfuse span sets them.
    return span.attributes or {}


def _span_id(context: SpanContext | None) -> int | None:
    return context.span_id if context else None


def _trace_id(span: ReadableSpan) -> str:
    context = span.get_span_context()
    assert context is not None, "a finished span always has a context"
    return format(context.trace_id, "032x")


def _agents(spans: list[ReadableSpan]) -> list[ReadableSpan]:
    return [s for s in spans if _attributes(s)["langfuse.observation.type"] == "agent"]


def _root(spans: list[ReadableSpan]) -> ReadableSpan:
    return next(s for s in spans if s.parent is None)


def _attribute(span: ReadableSpan, name: str) -> Any:
    # Langfuse writes input, output and metadata values as JSON strings.
    return json.loads(_attributes(span)[f"langfuse.observation.{name}"])


def _metadata(spans: list[ReadableSpan], name: str) -> list[Any]:
    return [_attribute(s, f"metadata.{name}") for s in spans]


async def test_langfuse_each_attempt_is_an_agent_observation(langfuse):
    _, spans = await _traced(langfuse, model(BAD_OUTPUT, *FULL_RUN))

    assert [s.name for s in _agents(spans)] == [
        "intake",
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


async def test_langfuse_agent_observations_belong_to_the_run(langfuse):
    _, spans = await _traced(langfuse)

    assert {_span_id(s.parent) for s in _agents(spans)} == {
        _span_id(_root(spans).get_span_context())
    }


async def test_langfuse_run_observation_is_named_after_the_case(langfuse):
    _, spans = await _traced(langfuse)

    assert _root(spans).name == "APP-002"


async def test_langfuse_run_observation_input_is_the_raw_application(langfuse):
    # The trace's own input, the first thing shown when the trace is opened.
    _, spans = await _traced(langfuse)

    assert _attribute(_root(spans), "input")["business_id"] == "BUS-002"


async def test_langfuse_run_observation_output_is_the_run_result(langfuse):
    _, spans = await _traced(langfuse)

    assert _attribute(_root(spans), "output")["score_min"] == 55


async def test_langfuse_records_carry_the_run_trace_id(langfuse):
    attempts, spans = await _traced(langfuse)

    assert {a.trace_id for a in attempts} == {_trace_id(_root(spans))}


async def test_langfuse_agent_observation_holds_what_the_agent_received(langfuse):
    _, spans = await _traced(langfuse)

    assert _attribute(_agents(spans)[1], "input")["business_id"] == "BUS-002"


async def test_langfuse_agent_observation_holds_what_the_agent_produced(langfuse):
    _, spans = await _traced(langfuse)

    assert _attribute(_agents(spans)[1], "output")["claims_in_lookback"][0]["claim_id"] == (
        "CLM-002-01"
    )


async def test_langfuse_failed_attempt_observation_is_an_error(langfuse):
    _, spans = await _traced(langfuse, model(BAD_OUTPUT, *FULL_RUN))
    failed = _agents(spans)[0]

    assert (
        _attributes(failed)["langfuse.observation.level"],
        _attributes(failed)["langfuse.observation.status_message"],
    ) == ("ERROR", "StructuredOutputError: bad output")


async def test_langfuse_retried_stage_observations_are_numbered_by_attempt(langfuse):
    # A retried stage shows twice in the trace; the attempt number tells the rows apart.
    _, spans = await _traced(langfuse, model(BAD_OUTPUT, *FULL_RUN))

    assert _metadata(_agents(spans), "attempt") == [1, 2, 1, 1, 1]


async def test_langfuse_agent_observation_names_its_prompt_version(langfuse):
    _, spans = await _traced(langfuse)

    assert _metadata(_agents(spans), "prompt_version") == [
        "intake_v1",
        "enrichment_v2",
        "risk_scoring_v1",
        "recommendation_v1",
    ]


async def test_trace_run_without_langfuse_still_records_attempts():
    attempts: list[AttemptRecord] = []
    tracer = Tracer(write=attempts.append)

    with tracer.trace_run("APP-002", "run-1", input=RAW_APPLICATION):
        await build_graph(retry_policy=FAST_RETRY, node_timeout_s=5).ainvoke(
            state(), config(), context=dependencies(tracer=tracer)
        )

    assert [a.stage for a in attempts] == [
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


def test_trace_run_without_langfuse_keeps_the_run_output():
    # The caller sets the output whether or not Langfuse is configured.
    tracer = Tracer(write=lambda _: None)

    with tracer.trace_run("APP-002", "run-1", input=RAW_APPLICATION) as traced_run:
        traced_run.output = {"score_min": 55}

    assert traced_run.output == {"score_min": 55}


# The service: one trace per run, ending with the saved result


async def _served(langfuse, tmp_path) -> tuple[RunResult, list[ReadableSpan]]:
    client, exporter = langfuse
    result = await process(tmp_path, tracer=Tracer(write=lambda _: None, langfuse=client))
    client.flush()
    return result, list(exporter.get_finished_spans())


async def test_langfuse_service_run_observation_output_is_the_result(langfuse, tmp_path):
    _, spans = await _served(langfuse, tmp_path)

    assert _attribute(_root(spans), "output")["final_recommendation"]["decision"] == "refer"


async def test_langfuse_service_result_carries_the_run_trace_id(langfuse, tmp_path):
    result, spans = await _served(langfuse, tmp_path)

    assert result.trace_id == _trace_id(_root(spans))
