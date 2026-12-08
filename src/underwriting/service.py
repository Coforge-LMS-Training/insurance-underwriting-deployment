"""The one entry point for a case: run it through the graph, save its result, resume a stopped run,
prepare the recommendation agent's input by running it as far as risk scoring, or run the
recommendation on such an input.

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
from langgraph.types import StateSnapshot
from pydantic import BaseModel, ConfigDict

from underwriting.graph import CaseState, Dependencies, UnderwritingGraph
from underwriting.schemas import (
    FinalRecommendation,
    RecommendationInput,
    RiskAssessment,
    StageFailure,
    ValidationIssue,
)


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


class InputPolicyMismatchError(RunRejectedError):
    """A recommendation input was prepared under a different policy from the one loaded now."""


class RunResult(BaseModel):
    """What one run concluded, saved to {results_dir}/{case_id}/{run_id}.json."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    run_id: str
    thread_id: str
    trace_id: str | None
    policy_version: str
    # The run that prepared this one's input, when the earlier stages ran separately.
    source_run_id: str | None = None
    status: Literal["decided", "escalated"]
    risk_assessment: RiskAssessment | None
    final_recommendation: FinalRecommendation | None
    escalation_reason: str | None
    # What an escalation needs resolved: the application fields to complete or correct, or
    # the required records that weren't found. Defaults let earlier result files still load.
    validation_issues: list[ValidationIssue] = []
    missing_sources: list[str] = []
    failure: StageFailure | None
    started_at: datetime
    # The run's processing time, measured, not summed from the attempts. A run that was
    # stopped and resumed adds the time each earlier invocation ran (its first to its last
    # checkpoint), never the waits between invocations; a recovered result is that sum.
    duration_ms: float


# The checkpoint metadata key naming the graph invocation that wrote the checkpoint.
INVOCATION_KEY = "underwriting_invocation"


def result_path(results_dir: Path, case_id: str, run_id: str) -> Path:
    return results_dir / case_id / f"{run_id}.json"


def recommendation_input_path(inputs_dir: Path, case_id: str) -> Path:
    """One file per case: preparing the case again replaces it."""
    return inputs_dir / f"{case_id}.json"


def load_recommendation_input(inputs_dir: Path, case_id: str) -> RecommendationInput:
    """A saved input, validated against its contract: an edited or damaged file is rejected."""
    path = recommendation_input_path(inputs_dir, case_id)
    prepared = RecommendationInput.model_validate_json(path.read_text(encoding="utf-8"))
    if prepared.case_id != case_id:
        raise CaseIdMismatchError(f"{path} holds the input for {prepared.case_id}, not {case_id}")
    return prepared


async def process_application(
    case_id: str,
    raw_application: dict[str, Any],
    *,
    graph: UnderwritingGraph,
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
    with _claim(case_id, run_id):
        await _reject_existing(graph, case_id, run_id)
        return await _run(
            graph,
            config,
            case_id=case_id,
            run_id=run_id,
            start=_start(case_id, run_id, raw_application, deps),
            application=raw_application,
            deps=deps,
            results_dir=results_dir,
        )


async def prepare_recommendation_input(
    case_id: str,
    raw_application: dict[str, Any],
    *,
    graph: UnderwritingGraph,
    deps: Dependencies,
    results_dir: Path,
    inputs_dir: Path,
    run_id: str | None = None,
) -> RecommendationInput | RunResult:
    """Run a case on a new thread up to and including risk scoring, and save and return what
    the recommendation agent needs to finish it elsewhere.

    A case that escalates first (an incomplete application, missing records, a stage that kept
    failing) has nothing to recommend on: its result is saved and returned instead, as
    `process_application` would. The stopped run keeps its checkpoints, so `resume_run` can
    still finish it locally. The graph must have a checkpointer, which the stop needs.
    """
    run_id = run_id or str(uuid4())
    _check_case_id(case_id, raw_application)
    config = _config(case_id, run_id)
    with _claim(case_id, run_id):
        await _reject_existing(graph, case_id, run_id)
        started_at, clock = datetime.now(UTC), time.monotonic()
        tagged: RunnableConfig = {**config, "metadata": {INVOCATION_KEY: uuid4().hex}}
        with deps.tracer.trace_run(case_id, run_id, input=raw_application) as traced_run:
            await graph.ainvoke(
                _start(case_id, run_id, raw_application, deps),
                tagged,
                context=deps,
                # Before recommendation, not after risk scoring: a risk scoring failure's error
                # handler goes on to escalate, which must still run.
                interrupt_before=["recommendation"],
            )
            stopped = (await graph.aget_state(config)).values
            if stopped.get("status"):
                result = _result(
                    stopped,
                    trace_id=deps.tracer.trace_id(),
                    started_at=started_at,
                    duration_ms=(time.monotonic() - clock) * 1000,
                )
                _save(result, results_dir)
                traced_run.output = result
                return result
            prepared = RecommendationInput(
                case_id=case_id,
                source_run_id=run_id,
                policy_version=stopped["policy_version"],
                policy_hash=stopped["policy_hash"],
                validated_application=stopped["validated_application"],
                enrichment_data=stopped["enrichment_data"],
                risk_assessment=stopped["risk_assessment"],
            )
            _write_atomically(recommendation_input_path(inputs_dir, case_id), prepared)
            traced_run.output = prepared
    return prepared


async def run_recommendation(
    prepared: RecommendationInput,
    *,
    graph: UnderwritingGraph,
    deps: Dependencies,
    results_dir: Path,
    run_id: str | None = None,
) -> RunResult:
    """Finish a prepared case on a new thread: recommendation, then the guardrail.

    `graph` is the recommendation graph. The input must come from the policy loaded now, so
    the recommendation is made and checked under the rules its score was computed with.
    """
    case_id = prepared.case_id
    if (prepared.policy_version, prepared.policy_hash) != (
        deps.policy.policy_version,
        deps.policy.content_hash,
    ):
        raise InputPolicyMismatchError(
            f"{case_id}'s recommendation input was prepared under policy "
            f"{prepared.policy_version}; the loaded policy {deps.policy.policy_version} differs "
            "in version or contents; prepare the case again"
        )
    run_id = run_id or str(uuid4())
    config = _config(case_id, run_id)
    with _claim(case_id, run_id):
        await _reject_existing(graph, case_id, run_id)
        application = prepared.validated_application.application.model_dump(mode="json")
        start: CaseState = {
            # The application as intake validated it: the original submission wasn't saved.
            **_start(case_id, run_id, application, deps),
            "source_run_id": prepared.source_run_id,
            "validated_application": prepared.validated_application,
            "enrichment_data": prepared.enrichment_data,
            "risk_assessment": prepared.risk_assessment,
        }
        return await _run(
            graph,
            config,
            case_id=case_id,
            run_id=run_id,
            start=start,
            application=application,
            deps=deps,
            results_dir=results_dir,
        )


async def resume_run(
    case_id: str,
    run_id: str,
    *,
    graph: UnderwritingGraph,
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
    with _claim(case_id, run_id):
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
                f"policy {deps.policy.policy_version} differs in version or contents; start a "
                "new run of the case"
            )
        history = [snapshot async for snapshot in graph.aget_state_history(config)]
        pending = next((snapshot for snapshot in history if snapshot.next), None)
        if pending is None:
            raise RunNotResumableError(f"{case_id} run {run_id} has no checkpoint with work left")
        return await _run(
            graph,
            pending.config,
            case_id=case_id,
            run_id=run_id,
            start=None,
            application=latest.values["raw_application"],
            deps=deps,
            results_dir=results_dir,
            started_at=_checkpoint_time(history[-1]),
            earlier_ms=_active_ms(history),
        )


async def _run(
    graph: UnderwritingGraph,
    config: RunnableConfig,
    *,
    case_id: str,
    run_id: str,
    start: CaseState | None,
    application: dict[str, Any],
    deps: Dependencies,
    results_dir: Path,
    started_at: datetime | None = None,
    earlier_ms: float = 0,
) -> RunResult:
    """Invoke the graph and save the result. A resume passes the run's original start and
    the time its earlier invocations ran."""
    started_at, clock = started_at or datetime.now(UTC), time.monotonic()
    # LangGraph saves config metadata in each checkpoint, so a later resume or recovery can
    # tell this invocation's checkpoints apart and time it.
    tagged: RunnableConfig = {**config, "metadata": {INVOCATION_KEY: uuid4().hex}}
    with deps.tracer.trace_run(case_id, run_id, input=application) as traced_run:
        final = await graph.ainvoke(start, tagged, context=deps)
        result = _result(
            final,
            trace_id=deps.tracer.trace_id(),
            started_at=started_at,
            duration_ms=earlier_ms + (time.monotonic() - clock) * 1000,
        )
        _save(result, results_dir)
        traced_run.output = result
    return result


async def _recover_result(
    graph: UnderwritingGraph, config: RunnableConfig, results_dir: Path
) -> RunResult:
    """Save a finished run's result from its checkpoints, without running any agent.

    Its checkpoints give its timing. The Langfuse trace ID isn't checkpointed; the run's JSONL
    attempt records hold it.
    """
    history = [snapshot async for snapshot in graph.aget_state_history(config)]
    result = _result(
        history[0].values,
        trace_id=None,
        started_at=_checkpoint_time(history[-1]),
        duration_ms=_active_ms(history),
    )
    _save(result, results_dir)
    return result


def _active_ms(history: list[StateSnapshot]) -> float:
    """How long the run's invocations ran: each one's first to last checkpoint, summed.

    An invocation checkpoints as it starts and as it stops, whether it finished or failed, so
    the time between invocations (downtime, the wait before a resume) isn't counted. Checkpoints
    written before invocations were tagged count as one invocation.
    """
    times: dict[str, list[datetime]] = {}
    for snapshot in history:
        invocation = (snapshot.metadata or {}).get(INVOCATION_KEY, "")
        times.setdefault(invocation, []).append(_checkpoint_time(snapshot))
    return sum((max(t) - min(t)).total_seconds() * 1000 for t in times.values())


def _checkpoint_time(snapshot: StateSnapshot) -> datetime:
    # LangGraph leaves created_at unset only on the empty snapshot of a thread with no
    # checkpoint; a snapshot from the history always comes from a saved checkpoint.
    if snapshot.created_at is None:
        raise RuntimeError(f"Checkpoint {snapshot.config} has no creation time")
    return datetime.fromisoformat(snapshot.created_at)


def _result(
    final: dict[str, Any], *, trace_id: str | None, started_at: datetime, duration_ms: float
) -> RunResult:
    enrichment = final.get("enrichment_data")
    return RunResult(
        case_id=final["case_id"],
        run_id=final["run_id"],
        thread_id=_thread_id(final["case_id"], final["run_id"]),
        trace_id=trace_id,
        policy_version=final["policy_version"],
        source_run_id=final.get("source_run_id"),
        status=final["status"],
        risk_assessment=final.get("risk_assessment"),
        final_recommendation=final.get("final_recommendation"),
        escalation_reason=final.get("escalation_reason"),
        validation_issues=final.get("validation_issues") or [],
        missing_sources=enrichment.missing_sources if enrichment is not None else [],
        failure=final.get("failure"),
        started_at=started_at,
        duration_ms=duration_ms,
    )


async def _reject_existing(graph: UnderwritingGraph, case_id: str, run_id: str) -> None:
    # LangGraph would merge the new input into the old thread's state, carrying its decision.
    if (await graph.aget_state(_config(case_id, run_id))).values:
        raise RunAlreadyExistsError(f"{case_id} run {run_id} already exists; use a new run_id")


def _start(
    case_id: str, run_id: str, raw_application: dict[str, Any], deps: Dependencies
) -> CaseState:
    return {
        "case_id": case_id,
        "run_id": run_id,
        "policy_version": deps.policy.policy_version,
        "policy_hash": deps.policy.content_hash,
        "raw_application": raw_application,
    }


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
def _claim(case_id: str, run_id: str) -> Iterator[None]:
    """Hold the thread for one call; a concurrent start or resume of it is rejected."""
    thread_id = _thread_id(case_id, run_id)
    if thread_id in _RUNNING:
        raise RunInProgressError(f"{thread_id} is already being run")
    _RUNNING.add(thread_id)
    try:
        yield
    finally:
        _RUNNING.discard(thread_id)


def _thread_id(case_id: str, run_id: str) -> str:
    return f"{case_id}:{run_id}"


def _config(case_id: str, run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": _thread_id(case_id, run_id)}}


def _save(result: RunResult, results_dir: Path) -> None:
    _write_atomically(result_path(results_dir, result.case_id, result.run_id), result)


def _write_atomically(path: Path, contents: BaseModel) -> None:
    """A crash mid-write leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(contents.model_dump_json(indent=2), encoding="utf-8")
    partial.replace(path)
