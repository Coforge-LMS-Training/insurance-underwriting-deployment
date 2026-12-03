"""The one entry point for a case: run it through the graph, save its result, resume a stopped run.

Each run gets a new run_id and so a new checkpoint thread: it never inherits an earlier run's
state, and its result file never overwrites another run's.
"""

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict

from underwriting.graph import CaseState, Dependencies
from underwriting.schemas import FinalRecommendation, RiskAssessment, StageFailure


class RunNotResumableError(Exception):
    """The run has no checkpoint with work left: it never ran, or it already finished."""


class RunResult(BaseModel):
    """What one run concluded, saved to {results_dir}/{case_id}/{run_id}.json."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    run_id: str
    thread_id: str
    trace_id: str | None
    policy_version: str
    status: Literal["decided", "escalated"]
    risk_assessment: RiskAssessment | None
    final_recommendation: FinalRecommendation | None
    escalation_reason: str | None
    failure: StageFailure | None
    started_at: datetime
    # Measured once for the whole run, not summed from the attempts.
    duration_ms: float


def result_path(results_dir: Path, case_id: str, run_id: str) -> Path:
    return results_dir / case_id / f"{run_id}.json"


async def process_application(
    case_id: str,
    raw_application: dict[str, Any],
    *,
    graph: CompiledStateGraph,
    deps: Dependencies,
    results_dir: Path,
    run_id: str | None = None,
) -> RunResult:
    """Run a case on a new thread and save its result.

    A technical failure (a rejected request, a configuration error, a bug) propagates and
    saves no result; its checkpoints stay, so `resume_run` can finish the run.
    """
    run_id = run_id or str(uuid4())
    start: CaseState = {
        "case_id": case_id,
        "run_id": run_id,
        "policy_version": deps.policy.policy_version,
        "raw_application": raw_application,
    }
    return await _run(graph, start, _config(case_id, run_id), raw_application, deps, results_dir)


async def resume_run(
    case_id: str,
    run_id: str,
    *,
    graph: CompiledStateGraph,
    deps: Dependencies,
    results_dir: Path,
) -> RunResult:
    """Finish a run stopped by a technical failure, on its own thread.

    LangGraph resumes from the latest checkpoint that still has work left, so the stages that
    finished are not run again. When the error handler re-raises, LangGraph writes a last
    checkpoint with nothing left to do, so that one can't be the starting point.
    """
    config = _config(case_id, run_id)
    latest = await graph.aget_state(config)
    if not latest.values or latest.values.get("status"):
        raise RunNotResumableError(f"{case_id} run {run_id} never ran or has already finished")
    pending = None
    async for snapshot in graph.aget_state_history(config):
        if snapshot.next:
            pending = snapshot
            break
    if pending is None:
        raise RunNotResumableError(f"{case_id} run {run_id} has no checkpoint with work left")
    application = latest.values["raw_application"]
    return await _run(graph, None, pending.config, application, deps, results_dir)


async def _run(
    graph: CompiledStateGraph,
    start: CaseState | None,
    config: RunnableConfig,
    application: dict[str, Any],
    deps: Dependencies,
    results_dir: Path,
) -> RunResult:
    thread_id = config["configurable"]["thread_id"]
    case_id, run_id = thread_id.split(":", 1)
    started_at, clock = datetime.now(UTC), time.monotonic()
    with deps.tracer.trace_run(case_id, run_id, input=application) as traced_run:
        final = await graph.ainvoke(start, config, context=deps)
        result = RunResult(
            case_id=case_id,
            run_id=run_id,
            thread_id=thread_id,
            trace_id=deps.tracer.trace_id(),
            policy_version=final["policy_version"],
            status=final["status"],
            risk_assessment=final.get("risk_assessment"),
            final_recommendation=final.get("final_recommendation"),
            escalation_reason=final.get("escalation_reason"),
            failure=final.get("failure"),
            started_at=started_at,
            duration_ms=(time.monotonic() - clock) * 1000,
        )
        _save(result, results_dir)
        traced_run.output = result
    return result


def _config(case_id: str, run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": f"{case_id}:{run_id}"}}


def _save(result: RunResult, results_dir: Path) -> None:
    """Write the result atomically: a crash mid-write leaves no partial result file."""
    path = result_path(results_dir, result.case_id, result.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    partial.replace(path)
