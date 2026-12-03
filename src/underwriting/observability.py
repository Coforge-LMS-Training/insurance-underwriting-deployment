"""One record per agent attempt: JSONL (authoritative for cost and latency) and Langfuse (visual).

Records are kept outside the graph state: LangGraph discards a failed attempt's state writes,
so a record kept there would vanish with the attempt it describes (PLAN.md Section 7).
"""

import asyncio
import time
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langfuse import Langfuse
from langgraph.runtime import ExecutionInfo
from pydantic import BaseModel, ConfigDict

from underwriting.models import ModelUsage
from underwriting.resilience import is_retryable


class AttemptRecord(BaseModel):
    """What one agent attempt received and produced, how long it took and what it cost."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    run_id: str
    thread_id: str | None
    trace_id: str | None
    stage: str
    attempt: int
    started_at: datetime
    ended_at: datetime
    duration_ms: float
    status: Literal["success", "error", "cancelled"]
    input: Any
    output: Any = None
    prompt_version: str | None
    # One entry per model call that reported usage. Empty means no call reported any: the
    # stage needed no call, or the call was cancelled first (its cost is unknown, not zero).
    usage: list[ModelUsage]
    error_type: str | None = None
    error_message: str | None = None
    retryable: bool | None = None


RecordWriter = Callable[[AttemptRecord], None]


def jsonl_writer(path: Path) -> RecordWriter:
    """Append each record to `path` as one JSON line, keeping earlier runs."""

    def write(record: AttemptRecord) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(record.model_dump_json() + "\n")

    return write


@dataclass
class Attempt:
    """What a running attempt reports: model usage as it happens, and the agent's output."""

    usage: list[ModelUsage] = field(default_factory=list)
    output: Any = None

    def record_usage(self, usage: ModelUsage) -> None:
        self.usage.append(usage)


@dataclass
class Run:
    """What a traced run reports when it ends: its result."""

    output: Any = None


@dataclass(frozen=True)
class Tracer:
    """Records every agent attempt; with a Langfuse client, also as a Langfuse observation."""

    write: RecordWriter
    langfuse: Langfuse | None = None

    def trace_id(self) -> str | None:
        """The current Langfuse trace, so records and results can link to it."""
        return self.langfuse.get_current_trace_id() if self.langfuse else None

    @contextmanager
    def trace_run(self, case_id: str, run_id: str, *, input: Any) -> Generator[Run]:
        """One Langfuse trace per run, so every attempt in it lands in the same trace.

        The run's input and the output the caller sets are the trace's own input and output,
        the first thing shown when the trace is opened.
        """
        run = Run()
        if self.langfuse is None:
            yield run
            return
        with self.langfuse.start_as_current_observation(
            name=case_id, as_type="chain", input=_data(input), metadata={"run_id": run_id}
        ) as span:
            yield run
            span.update(output=_data(run.output))

    @asynccontextmanager
    async def attempt(
        self,
        stage: str,
        case: Mapping[str, Any],
        execution: ExecutionInfo | None,
        *,
        input: Any,
        prompt_version: str | None,
    ) -> AsyncGenerator[Attempt]:
        if execution is None:
            # LangGraph sets it for every node; without it the attempt number is unknown.
            raise ValueError("an attempt is traced only inside a graph node")
        current = Attempt()
        received = _data(input)
        started_at, start = datetime.now(UTC), time.monotonic()
        status: Literal["success", "error", "cancelled"] = "error"
        error: Exception | None = None
        observation = (
            self.langfuse.start_as_current_observation(
                name=stage,
                as_type="agent",
                input=received,
                # A retried stage appears once per attempt; these tell the rows apart.
                metadata={"attempt": execution.node_attempt, "prompt_version": prompt_version},
            )
            if self.langfuse
            else nullcontext()
        )
        with observation as span:
            try:
                yield current
                status = "success"
            except asyncio.CancelledError:
                # A node timeout cancels the attempt; `except Exception` wouldn't see it.
                status = "cancelled"
                raise
            except Exception as raised:
                error = raised
                raise
            finally:
                produced = _data(current.output) if status == "success" else None
                failure = f"{type(error).__name__}: {error}" if error else None
                if status == "cancelled":
                    failure = "cancelled by the node timeout"
                if span is not None:
                    span.update(
                        output=produced,
                        level="ERROR" if failure else "DEFAULT",
                        status_message=failure,
                    )
                self.write(
                    AttemptRecord(
                        case_id=case["case_id"],
                        run_id=case["run_id"],
                        thread_id=execution.thread_id,
                        trace_id=self.trace_id(),
                        stage=stage,
                        attempt=execution.node_attempt,
                        started_at=started_at,
                        ended_at=datetime.now(UTC),
                        duration_ms=(time.monotonic() - start) * 1000,
                        status=status,
                        input=received,
                        output=produced,
                        prompt_version=prompt_version,
                        usage=current.usage,
                        error_type=type(error).__name__ if error else None,
                        error_message=str(error) if error else None,
                        retryable=is_retryable(error) if error else None,
                    )
                )


def _data(value: Any) -> Any:
    """Business data as JSON-ready values, so records hold what the agent saw, not objects.

    An agent that receives several inputs is traced with a dict of them, one entry each.
    """
    if isinstance(value, dict):
        return {key: _data(item) for key, item in value.items()}
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value
