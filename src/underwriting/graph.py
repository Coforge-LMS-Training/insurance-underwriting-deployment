"""The underwriting workflow as a LangGraph graph: nodes, routing, error handling, checkpoints.

Agents never see the case record: each node wrapper passes its agent only the typed inputs it
needs and returns the agent's output as a state update (PLAN.md Section 3).
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Required, TypedDict

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy
from pydantic import BaseModel

from underwriting import guardrail, schemas
from underwriting.agents import enrichment, intake, recommendation, risk_scoring
from underwriting.errors import build_retry_policy, is_retryable
from underwriting.models import ModelAdapter
from underwriting.observability import Tracer
from underwriting.policy import (
    ESC_INCOMPLETE_APPLICATION,
    ESC_MISSING_RECORDS,
    ESC_STAGE_FAILURE,
    Policy,
)
from underwriting.records import RecordsProvider
from underwriting.schemas import (
    EnrichmentData,
    FinalRecommendation,
    ProposedRecommendation,
    RiskAssessment,
    StageFailure,
    ValidatedApplication,
    ValidationIssue,
)

# 3 attempts with backoff and jitter.
DEFAULT_RETRY_POLICY = build_retry_policy()


# A node returns only the fields it writes; LangGraph merges them into the CaseState.
type CaseUpdate = dict[str, Any]


class CaseState(TypedDict, total=False):
    """The shared case record. Each stage writes only its own fields.

    The entry point always sets the five Required fields; the others appear as stages run.
    """

    case_id: Required[str]
    run_id: Required[str]
    policy_version: Required[str]
    policy_hash: Required[str]
    raw_application: Required[dict[str, Any]]
    # Set when the earlier stages ran in another run, which prepared this one's input.
    source_run_id: str | None
    validated_application: ValidatedApplication | None
    validation_issues: list[ValidationIssue]
    enrichment_data: EnrichmentData | None
    risk_assessment: RiskAssessment | None
    proposed_recommendation: ProposedRecommendation | None
    final_recommendation: FinalRecommendation | None
    status: Literal["decided", "escalated"]
    failure: StageFailure | None
    escalation_reason: str | None


class GuardrailCheck(Protocol):
    """Checks a proposed recommendation and returns the finalized decision."""

    async def __call__(
        self,
        proposed: ProposedRecommendation,
        *,
        case_id: str,
        run_id: str,
        source_run_id: str | None,
        validated: ValidatedApplication,
        enrichment: EnrichmentData,
        assessment: RiskAssessment,
        policy: Policy,
    ) -> FinalRecommendation: ...


async def _local_guardrail(
    proposed: ProposedRecommendation,
    *,
    case_id: str,
    run_id: str,
    source_run_id: str | None,
    validated: ValidatedApplication,
    enrichment: EnrichmentData,
    assessment: RiskAssessment,
    policy: Policy,
) -> FinalRecommendation:
    """Run the deterministic guardrail in-process."""
    # case_id/run_id/source_run_id are part of the GuardrailCheck contract for remote runners.
    _ = (case_id, run_id, source_run_id)
    return guardrail.check_recommendation(
        proposed,
        validated=validated,
        enrichment=enrichment,
        assessment=assessment,
        policy=policy,
    )


@dataclass(frozen=True)
class Dependencies:
    """What the agents are given, passed per run through LangGraph's runtime context."""

    policy: Policy
    model: ModelAdapter
    records: RecordsProvider
    tracer: Tracer
    # The system prompt the recommendation agent uses: `recommendation.prompt_version_for`.
    # No default, so an entrypoint can't forget it and get the Claude prompt on-prem.
    recommendation_prompt: str
    guardrail_check: GuardrailCheck = _local_guardrail


async def intake_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
    deps = runtime.context
    raw_application = state["raw_application"]
    async with deps.tracer.attempt(
        "intake",
        state,
        runtime.execution_info,
        input=raw_application,
        prompt_version=intake.PROMPT_VERSION,
    ) as attempt:
        result = await intake.intake_agent(
            raw_application,
            policy=deps.policy,
            model=deps.model,
            record_usage=attempt.record_usage,
        )
        attempt.output = result
    return {
        "validated_application": result.validated_application,
        "validation_issues": result.validation_issues,
    }


async def enrichment_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
    validated = state.get("validated_application")
    if validated is None:
        raise ValueError("enrichment needs a validated application; routing should prevent this")
    deps = runtime.context
    async with deps.tracer.attempt(
        "enrichment",
        state,
        runtime.execution_info,
        input=validated.application,
        prompt_version=enrichment.PROMPT_VERSION,
    ) as attempt:
        data = await enrichment.enrichment_agent(
            validated.application,
            policy=deps.policy,
            records=deps.records,
            model=deps.model,
            record_usage=attempt.record_usage,
        )
        attempt.output = data
    return {"enrichment_data": data}


async def risk_scoring_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
    validated, enrichment_data = state.get("validated_application"), state.get("enrichment_data")
    if validated is None or enrichment_data is None:
        raise ValueError(
            "risk scoring needs the application and its records; routing should prevent this"
        )
    deps = runtime.context
    async with deps.tracer.attempt(
        "risk_scoring",
        state,
        runtime.execution_info,
        input={"application": validated.application, "enrichment_data": enrichment_data},
        prompt_version=risk_scoring.PROMPT_VERSION,
    ) as attempt:
        assessment = await risk_scoring.risk_scoring_agent(
            validated.application,
            enrichment_data,
            policy=deps.policy,
            model=deps.model,
            record_usage=attempt.record_usage,
        )
        attempt.output = assessment
    return {"risk_assessment": assessment}


async def recommendation_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
    validated = state.get("validated_application")
    enrichment_data = state.get("enrichment_data")
    assessment = state.get("risk_assessment")
    if validated is None or enrichment_data is None or assessment is None:
        raise ValueError(
            "recommendation needs every earlier stage's output; routing should prevent this"
        )
    deps = runtime.context
    async with deps.tracer.attempt(
        "recommendation",
        state,
        runtime.execution_info,
        input={
            "validated_application": validated,
            "enrichment_data": enrichment_data,
            "risk_assessment": assessment,
        },
        prompt_version=deps.recommendation_prompt,
    ) as attempt:
        proposed = await recommendation.recommendation_agent(
            validated,
            enrichment_data,
            assessment,
            policy=deps.policy,
            model=deps.model,
            record_usage=attempt.record_usage,
            prompt_version=deps.recommendation_prompt,
        )
        attempt.output = proposed
    return {"proposed_recommendation": proposed}


async def guardrail_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
    """Check the proposal and finalize the case; a failed check forces a referral, as data."""
    proposed = state.get("proposed_recommendation")
    validated = state.get("validated_application")
    enrichment_data = state.get("enrichment_data")
    assessment = state.get("risk_assessment")
    if proposed is None or validated is None or enrichment_data is None or assessment is None:
        raise ValueError(
            "the guardrail needs the proposal and the case it was made for; "
            "routing should prevent this"
        )
    final = await runtime.context.guardrail_check(
        proposed,
        case_id=state["case_id"],
        run_id=state["run_id"],
        source_run_id=state.get("source_run_id"),
        validated=validated,
        enrichment=enrichment_data,
        assessment=assessment,
        policy=runtime.context.policy,
    )
    return {"final_recommendation": final, "status": "decided"}


async def escalate(state: CaseState) -> CaseUpdate:
    """Record why the case goes to human review; escalated cases never get a decision."""
    return {"status": "escalated", "escalation_reason": _escalation_reason(state)}


def _escalation_reason(state: CaseState) -> str:
    if state.get("failure") is not None:
        return ESC_STAGE_FAILURE
    if state.get("validation_issues"):
        return ESC_INCOMPLETE_APPLICATION
    enrichment = state.get("enrichment_data")
    if enrichment is not None and enrichment.missing_sources:
        return ESC_MISSING_RECORDS
    raise ValueError("escalate was reached without a reason to escalate")


def handle_stage_error(state: CaseState, error: NodeError) -> Command:
    """Shared by every LLM node; LangGraph calls it once the node's retries are used up.

    An operational failure escalates the case. Anything else (a rejected request, a
    configuration error, a bug) is re-raised, so it surfaces as a technical failure and is
    never recorded as an underwriting escalation.
    """
    if not is_retryable(error.error):
        raise error.error
    failure = StageFailure(
        stage=error.node, error_type=type(error.error).__name__, message=str(error.error)
    )
    return Command(update={"failure": failure}, goto="escalate")


def _after_intake(state: CaseState) -> Literal["enrichment", "escalate"]:
    return "escalate" if state.get("validation_issues") else "enrichment"


def _after_enrichment(state: CaseState) -> Literal["risk_scoring", "escalate"]:
    enrichment = state.get("enrichment_data")
    return "escalate" if enrichment is None or enrichment.missing_sources else "risk_scoring"


# The compiled graph: CaseState in and out, Dependencies as its runtime context.
type UnderwritingGraph = CompiledStateGraph[CaseState, Dependencies, CaseState, CaseState]


def build_graph(
    *,
    node_timeout_s: float,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    checkpointer: AsyncSqliteSaver | None = None,
) -> UnderwritingGraph:
    graph = StateGraph(CaseState, context_schema=Dependencies)
    llm_stage = _llm_stage(node_timeout_s, retry_policy)
    graph.add_node("intake", intake_node, **llm_stage)
    graph.add_node("enrichment", enrichment_node, **llm_stage)
    graph.add_node("risk_scoring", risk_scoring_node, **llm_stage)
    graph.add_node("recommendation", recommendation_node, **llm_stage)
    # Code, not a model call: nothing to retry or time out.
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("escalate", escalate)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", _after_intake, ["enrichment", "escalate"])
    graph.add_conditional_edges("enrichment", _after_enrichment, ["risk_scoring", "escalate"])
    graph.add_edge("risk_scoring", "recommendation")
    graph.add_edge("recommendation", "guardrail")
    graph.add_edge("guardrail", END)
    graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


def build_recommendation_graph(
    *,
    node_timeout_s: float,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    checkpointer: AsyncSqliteSaver | None = None,
) -> UnderwritingGraph:
    """The pipeline from recommendation on, for a case whose earlier stages ran elsewhere.

    Its start state carries their outputs, from a RecommendationInput. The nodes are the full
    pipeline's own, so the agent, retries, timeout and escalation behave the same.
    """
    graph = StateGraph(CaseState, context_schema=Dependencies)
    graph.add_node(
        "recommendation", recommendation_node, **_llm_stage(node_timeout_s, retry_policy)
    )
    graph.add_node("guardrail", guardrail_node)
    # handle_stage_error sends a failed stage here.
    graph.add_node("escalate", escalate)

    graph.add_edge(START, "recommendation")
    graph.add_edge("recommendation", "guardrail")
    graph.add_edge("guardrail", END)
    graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


def _llm_stage(node_timeout_s: float, retry_policy: RetryPolicy) -> dict[str, Any]:
    return {
        "retry_policy": retry_policy,
        "timeout": node_timeout_s,
        "error_handler": handle_stage_error,
    }


def checkpoint_serializer() -> JsonPlusSerializer:
    """A serializer that rebuilds only the pipeline's own contracts from a checkpoint.

    By default LangGraph rebuilds any type a checkpoint names, so whoever can write to the
    database could choose what runs on load; it also warns that unlisted types will be
    blocked in a future version. An unlisted type comes back as plain data.
    """
    contracts = [
        (schemas.__name__, name)
        for name, value in vars(schemas).items()
        if isinstance(value, type)
        and issubclass(value, BaseModel)
        and value.__module__ == schemas.__name__
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=contracts)


@asynccontextmanager
async def open_checkpointer(path: Path) -> AsyncGenerator[AsyncSqliteSaver]:
    """SQLite checkpoints with the restricted serializer (from_conn_string can't take one)."""
    async with aiosqlite.connect(path) as connection:
        yield AsyncSqliteSaver(connection, serde=checkpoint_serializer())
