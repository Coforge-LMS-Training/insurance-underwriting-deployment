"""The one entry point for a case: run it through the graph, save its result, resume a stopped run.

Each run gets a new run_id and so a new checkpoint thread: it never inherits an earlier run's
state, and its result file never overwrites another run's. A fresh run on a thread that already
has checkpoints is rejected.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict

from underwriting.graph import CaseState, Dependencies
from underwriting.schemas import FinalRecommendation, RiskAssessment, StageFailure


class RunRejectedError(Exception):
    """The service refused to start or resume a run; no agent ran."""


class RunAlreadyExistsError(RunRejectedError):
    """A fresh run named a thread that already has checkpoints."""


class CaseIdMismatchError(RunRejectedError):
    """The application names a different case from the one the service was asked to run."""


class RunInProgressError(RunRejectedError):
    """Another call in this process is already running this thread."""


class RunNotResumableError(RunRejectedError):
    """The run has no checkpoint with work left: it never ran, or it already finished."""


class LegacyCheckpointError(RunNotResumableError):
    """The run was checkpointed before policy hashes were recorded."""


class PolicyMismatchError(RunNotResumableError):
    """The run started under a different policy version from the one loaded now."""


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
    # Measured once for the whole run, not summed from the attempts; a recovered result
    # takes it from the run's first and last checkpoints.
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
    _check_case_id(case_id, raw_application)
    config = _config(case_id, run_id)
    with _claim(config):
        # LangGraph would merge the new input into the old thread's state, carrying its decision.
        if (await graph.aget_state(config)).values:
            raise RunAlreadyExistsError(f"{case_id} run {run_id} already exists; use a new run_id")
        start: CaseState = {
            "case_id": case_id,
            "run_id": run_id,
            "policy_version": deps.policy.policy_version,
            "policy_hash": deps.policy.content_hash,
            "raw_application": raw_application,
        }
        return await _run(graph, start, config, raw_application, deps, results_dir)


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
    checkpoint with nothing left to do, so that one can't be the starting point. A run that
    finished but failed to save its result gets the result from its last checkpoint instead.
    """
    config = _config(case_id, run_id)
    with _claim(config):
        latest = await graph.aget_state(config)
        if not latest.values:
            raise RunNotResumableError(f"{case_id} run {run_id} never ran")
        if latest.values.get("status"):
            if result_path(results_dir, case_id, run_id).exists():
                raise RunNotResumableError(f"{case_id} run {run_id} has already finished")
            return await _recover_result(graph, config, results_dir)
        if "policy_hash" not in latest.values:
            raise LegacyCheckpointError(
                f"{case_id} run {run_id} was checkpointed before policy hashes were recorded, so "
                "the policy it ran under can't be verified; start a new run of the case"
            )
        # The hash catches a policy edited without a new version number.
        started_under = (latest.values["policy_version"], latest.values.get("policy_hash"))
        if started_under != (deps.policy.policy_version, deps.policy.content_hash):
            raise PolicyMismatchError(
                f"{case_id} run {run_id} started under policy {started_under[0]}; the loaded "
                f"policy {deps.policy.policy_version} differs in version or contents"
            )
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
        result = _result(
            final,
            trace_id=deps.tracer.trace_id(),
            started_at=started_at,
            duration_ms=(time.monotonic() - clock) * 1000,
        )
        _save(result, results_dir)
        traced_run.output = result
    return result


async def _recover_result(
    graph: CompiledStateGraph, config: RunnableConfig, results_dir: Path
) -> RunResult:
    """Save a finished run's result from its checkpoints, without running any agent.

    Its first checkpoint was written as it started and its last as it finished, so they give
    its timing. The Langfuse trace ID isn't checkpointed; the run's JSONL attempt records hold it.
    """
    history = [snapshot async for snapshot in graph.aget_state_history(config)]
    started_at = datetime.fromisoformat(history[-1].created_at)
    finished_at = datetime.fromisoformat(history[0].created_at)
    result = _result(
        history[0].values,
        trace_id=None,
        started_at=started_at,
        duration_ms=(finished_at - started_at).total_seconds() * 1000,
    )
    _save(result, results_dir)
    return result


def _result(
    final: dict[str, Any], *, trace_id: str | None, started_at: datetime, duration_ms: float
) -> RunResult:
    return RunResult(
        case_id=final["case_id"],
        run_id=final["run_id"],
        thread_id=f"{final['case_id']}:{final['run_id']}",
        trace_id=trace_id,
        policy_version=final["policy_version"],
        status=final["status"],
        risk_assessment=final.get("risk_assessment"),
        final_recommendation=final.get("final_recommendation"),
        escalation_reason=final.get("escalation_reason"),
        failure=final.get("failure"),
        started_at=started_at,
        duration_ms=duration_ms,
    )


def _check_case_id(case_id: str, raw_application: dict[str, Any]) -> None:
    named = raw_application.get("case_id")
    # A missing or invalid ID is intake's to report, as an incomplete application.
    if isinstance(named, str) and named.strip() and named != case_id:
        raise CaseIdMismatchError(f"Asked to run {case_id}, but the application is {named}")


# Threads being started or resumed in this process. Checking for checkpoints and then writing
# them isn't atomic, so concurrent calls on one thread would both pass the check. This guards
# one process, which is how the CLI runs; processes sharing a database would need an atomic
# reservation in the database itself.
_RUNNING: set[str] = set()


@contextmanager
def _claim(config: RunnableConfig) -> Iterator[None]:
    """Hold the thread for one call; a concurrent start or resume of it is rejected."""
    thread_id = config["configurable"]["thread_id"]
    if thread_id in _RUNNING:
        raise RunInProgressError(f"{thread_id} is already being run")
    _RUNNING.add(thread_id)
    try:
        yield
    finally:
        _RUNNING.discard(thread_id)


def _config(case_id: str, run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": f"{case_id}:{run_id}"}}


def _save(result: RunResult, results_dir: Path) -> None:
    """Write the result atomically: a crash mid-write leaves no partial result file."""
    path = result_path(results_dir, result.case_id, result.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    partial.replace(path)
