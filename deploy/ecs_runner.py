"""Thin one-shot ECS entrypoint running the recommendation agent with remote Guardrail Lambda."""

import argparse
import asyncio
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy

from deploy.guardrail_client import GuardrailCheck, GuardrailInvocationError, LambdaGuardrailClient
from underwriting.agents.recommendation import prompt_version_for
from underwriting.config import Settings
from underwriting.deploy import ARTIFACTS, INPUTS_DIR, USAGE_ERROR, _log, _log_attempt
from underwriting.errors import ConfigurationError
from underwriting.graph import (
    DEFAULT_RETRY_POLICY,
    CaseState,
    CaseUpdate,
    Dependencies,
    UnderwritingGraph,
    escalate,
    handle_stage_error,
    open_checkpointer,
    recommendation_node,
)
from underwriting.models import ModelAdapter, build_model_adapter
from underwriting.observability import Tracer
from underwriting.policy import load_policy
from underwriting.records import load_records
from underwriting.service import (
    RunRejectedError,
    load_recommendation_input,
    recommendation_input_path,
    run_recommendation,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse one or more prepared case IDs for the ECS recommendation task."""
    parser = argparse.ArgumentParser(
        prog="deploy.ecs_runner",
        description="Run the recommendation agent on ECS and finalize via the Guardrail Lambda.",
    )
    parser.add_argument("case_ids", nargs="+", metavar="CASE_ID")
    return parser.parse_args(argv)


def _build_ecs_recommendation_graph(
    *,
    node_timeout_s: float,
    guardrail_check: GuardrailCheck,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    checkpointer: AsyncSqliteSaver | None = None,
) -> UnderwritingGraph:
    """Compose the recommendation graph using the shared nodes and remote Guardrail Lambda."""

    async def remote_guardrail_node(state: CaseState, runtime: Runtime[Dependencies]) -> CaseUpdate:
        """Delegate guardrail verification and persistence to the remote Guardrail Lambda."""
        proposed = state.get("proposed_recommendation")
        validated = state.get("validated_application")
        enrichment_data = state.get("enrichment_data")
        assessment = state.get("risk_assessment")
        if proposed is None or validated is None or enrichment_data is None or assessment is None:
            raise ValueError("the guardrail needs the proposal and the case it was made for")
        final = await guardrail_check(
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

    graph = StateGraph(CaseState, context_schema=Dependencies)
    graph.add_node(
        "recommendation",
        recommendation_node,
        retry_policy=retry_policy,
        timeout=node_timeout_s,
        error_handler=handle_stage_error,
    )
    graph.add_node("guardrail", remote_guardrail_node)
    graph.add_node("escalate", escalate)

    graph.add_edge(START, "recommendation")
    graph.add_edge("recommendation", "guardrail")
    graph.add_edge("guardrail", END)
    graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


async def run_cases(
    case_ids: Sequence[str],
    settings: Settings,
    *,
    guardrail_check: GuardrailCheck,
    model_factory: Callable[[str], ModelAdapter] | None = None,
    inputs_dir: Path = INPUTS_DIR,
    artifacts_dir: Path = ARTIFACTS,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
) -> int:
    """Run prepared cases through recommendation and the injected remote guardrail."""
    policy, records = load_policy(), load_records()
    tracer = Tracer(write=_log_attempt)
    build_model = model_factory or (lambda case_id: build_model_adapter(settings, case_id=case_id))

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir = artifacts_dir / "results"
    async with open_checkpointer(artifacts_dir / "checkpoints.sqlite") as checkpointer:
        graph = _build_ecs_recommendation_graph(
            node_timeout_s=settings.node_timeout_s,
            guardrail_check=guardrail_check,
            retry_policy=retry_policy,
            checkpointer=checkpointer,
        )
        for case_id in case_ids:
            deps = Dependencies(
                policy=policy,
                model=build_model(case_id),
                records=records,
                tracer=tracer,
                recommendation_prompt=prompt_version_for(settings.provider),
            )
            result = await run_recommendation(
                load_recommendation_input(inputs_dir, case_id),
                graph=graph,
                deps=deps,
                results_dir=results_dir,
            )
            _log("result", **result.model_dump(mode="json"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ECS Fargate one-shot recommendation task."""
    args = parse_args(argv)
    if missing := [
        cid for cid in args.case_ids if not recommendation_input_path(INPUTS_DIR, cid).exists()
    ]:
        _log("rejected", error=f"No input in {INPUTS_DIR} for {missing}; prepare them first")
        return USAGE_ERROR

    # A local run reads .env; ECS injects runtime variables and Secrets Manager secrets directly.
    load_dotenv(Path(".env"))
    lambda_name = os.environ.get("GUARDRAIL_LAMBDA_NAME", "").strip()
    if not lambda_name:
        _log("rejected", error="GUARDRAIL_LAMBDA_NAME is not set")
        return 1

    # ECS runs Foundry-only by default so no OpenAI fallback key is required.
    env = {"UNDERWRITING_USE_FALLBACK": "false", **os.environ}
    try:
        settings = Settings.from_env(env)
        guardrail_client = LambdaGuardrailClient(
            lambda_name, region_name=os.environ.get("AWS_REGION")
        )
        return asyncio.run(run_cases(args.case_ids, settings, guardrail_check=guardrail_client))
    except (RunRejectedError, ConfigurationError, GuardrailInvocationError) as error:
        _log("rejected", error=str(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
