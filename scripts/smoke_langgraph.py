"""Phase 0 smoke checks: confirm the installed libraries behave the way PLAN.md assumes.

Offline checks build tiny throwaway graphs and a fake Foundry endpoint; they need no
credentials. `--live` adds one small structured call through the model adapter (sending its
trace to Langfuse when keys are set) and one direct call to the OpenAI fallback model.

    uv run python scripts/smoke_langgraph.py           # offline checks
    uv run python scripts/smoke_langgraph.py --live    # plus the live call
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib.metadata import version
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

import httpx2
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from underwriting.config import Settings
from underwriting.errors import (
    ConfigurationError,
    InjectedTimeout,
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    build_retry_policy,
    is_retryable,
)
from underwriting.models import ModelUsage, Prompt, build_model_adapter
from underwriting.models.foundry import build_foundry_adapter
from underwriting.models.openai import build_openai_adapter

FAST_RETRY = build_retry_policy(initial_interval=0.01)
# USD per million tokens (input, output); platform.claude.com pricing, checked 2026-12-02, and
# openai.com API pricing, checked 2026-12-04. Keyed by model ID: this assumes the Foundry
# deployment is named after its model, the Foundry default.
PRICE_PER_MTOK = {"claude-opus-5": (5.00, 25.00), "gpt-4o": (2.50, 10.00)}
PROMPT = Prompt(system="Answer arithmetic questions.", user="What is 2 + 2?")


class State(TypedDict, total=False):
    visited: Annotated[list[str], add]
    failure: str | None


class Answer(BaseModel):
    answer: int


@dataclass
class Result:
    name: str
    status: str  # PASS, FAIL or SKIP
    detail: str


# --- graph helpers ----------------------------------------------------------------------


def escalate_or_reraise(state: State, error: NodeError) -> Command:
    """The shared error handler shape from PLAN.md §8."""
    if not is_retryable(error.error):
        raise error.error
    return Command(update={"failure": type(error.error).__name__}, goto="escalate")


async def escalate(state: State) -> State:
    return {"visited": ["escalate"]}


async def run_failing_stage(error: Exception) -> tuple[list[int], BaseException | None]:
    """Run a one-node graph whose node always raises `error`; return attempt numbers seen."""
    attempts: list[int] = []

    async def stage(state: State, runtime: Runtime) -> State:
        attempts.append(runtime.execution_info.node_attempt)
        raise error

    graph = StateGraph(State)
    graph.add_node("stage", stage, retry_policy=FAST_RETRY)
    graph.add_edge(START, "stage")
    graph.add_edge("stage", END)
    try:
        await graph.compile().ainvoke({"visited": []})
    except Exception as raised:  # noqa: BLE001 - the check inspects whatever escaped
        return attempts, raised
    return attempts, None


# --- offline checks ---------------------------------------------------------------------


async def check_retry_predicate() -> str:
    seen = {}
    for error in (InjectedTimeout("x"), StructuredOutputError("x"), ValueError("x")):
        attempts, raised = await run_failing_stage(error)
        assert isinstance(raised, type(error)), f"{type(error).__name__} escaped as {raised!r}"
        seen[type(error).__name__] = len(attempts)
    expected = {"InjectedTimeout": 3, "StructuredOutputError": 3, "ValueError": 1}
    assert seen == expected, f"attempts {seen}, expected {expected}"
    return "attempts: " + ", ".join(f"{name}={count}" for name, count in seen.items())


async def check_node_attempt() -> str:
    attempts, _ = await run_failing_stage(InjectedTimeout("x"))
    assert attempts == [1, 2, 3], f"node_attempt values {attempts}"
    return f"runtime.execution_info.node_attempt = {attempts}"


async def check_error_handler_escalates() -> str:
    calls: list[str] = []

    async def stage(state: State) -> State:
        calls.append("stage")
        raise InjectedTimeout("simulated")

    async def successor(state: State) -> State:
        calls.append("successor")
        return {"visited": ["successor"]}

    graph = StateGraph(State)
    graph.add_node("stage", stage, retry_policy=FAST_RETRY, error_handler=escalate_or_reraise)
    graph.add_node("successor", successor)
    graph.add_node("escalate", escalate)
    graph.add_edge(START, "stage")
    graph.add_edge("stage", "successor")
    graph.add_edge("successor", END)
    graph.add_edge("escalate", END)

    final = await graph.compile().ainvoke({"visited": []})
    assert calls == ["stage"] * 3, f"calls {calls}"
    assert final["visited"] == ["escalate"], f"visited {final['visited']}"
    assert final["failure"] == "InjectedTimeout"
    return "3 attempts, then escalate; successor never ran; failure=InjectedTimeout"


async def check_reraise_is_technical_failure() -> str:
    calls: list[str] = []

    async def stage(state: State) -> State:
        calls.append("stage")
        raise ConfigurationError("missing key")

    graph = StateGraph(State)
    graph.add_node("stage", stage, retry_policy=FAST_RETRY, error_handler=escalate_or_reraise)
    graph.add_node("escalate", escalate)
    graph.add_edge(START, "stage")
    graph.add_edge("stage", END)
    graph.add_edge("escalate", END)
    try:
        await graph.compile().ainvoke({"visited": []})
    except ConfigurationError:
        assert calls == ["stage"], f"calls {calls}"
        return "ConfigurationError propagated out of ainvoke after 1 attempt, no escalate"
    raise AssertionError("the re-raised error did not propagate")


def build_three_stage_graph(counts: dict[str, int], fail_once: list[bool]) -> StateGraph:
    def make_stage(name: str):
        async def stage(state: State) -> State:
            counts[name] += 1
            if name == "intake":
                counts["intake_saw_prior_state"] += bool(state.get("failure") or state["visited"])
            if name == "scoring" and fail_once and fail_once.pop():
                raise ConfigurationError("simulated technical failure")
            update: State = {"visited": [name]}
            if name == "scoring":
                update["failure"] = "marker written by run 1"
            return update

        return stage

    graph = StateGraph(State)
    for name in ("intake", "enrichment", "scoring"):
        graph.add_node(name, make_stage(name), error_handler=escalate_or_reraise)
    graph.add_node("escalate", escalate)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "enrichment")
    graph.add_edge("enrichment", "scoring")
    graph.add_edge("scoring", END)
    graph.add_edge("escalate", END)
    return graph


async def check_checkpoints() -> list[Result]:
    """Recovery, readback and case isolation, all against one temporary SQLite file."""
    results = []
    counts = {"intake": 0, "enrichment": 0, "scoring": 0, "intake_saw_prior_state": 0}
    fail_once = [True]
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "checkpoints.sqlite")
        run_1 = {"configurable": {"thread_id": "APP-002:run-1"}}

        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            graph = build_three_stage_graph(counts, fail_once).compile(checkpointer=saver)
            try:
                await graph.ainvoke({"visited": []}, run_1)
                raise AssertionError("scoring should have failed on the first run")
            except ConfigurationError:
                pass
            # On LangGraph 1.2.25 a handler that re-raises leaves a final checkpoint with
            # nothing pending, so a plain `None` resume on the thread silently does nothing.
            stopped = await graph.aget_state(run_1)
            assert stopped.next == (), f"latest checkpoint has pending {stopped.next}"
            await graph.ainvoke(None, run_1)
            assert counts["scoring"] == 1, "plain None resume re-ran scoring after all"

            # Recovery: resume from the latest checkpoint that still has pending work.
            resume_from = None
            async for snapshot in graph.aget_state_history(run_1):
                if snapshot.next:
                    resume_from = snapshot
                    break
            assert resume_from is not None and resume_from.next == ("scoring",)
            await graph.ainvoke(None, resume_from.config)
            assert counts == {
                "intake": 1,
                "enrichment": 1,
                "scoring": 2,
                "intake_saw_prior_state": 0,
            }, f"counts {counts}"
        results.append(
            Result(
                "resume_after_technical_error",
                "PASS",
                "plain None resume is a no-op after a re-raised error; resuming from the last "
                "checkpoint with pending work re-ran only scoring (intake, enrichment ran once)",
            )
        )

        # A brand-new saver on the same file proves the state was persisted, not cached.
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            graph = build_three_stage_graph(counts, fail_once).compile(checkpointer=saver)
            readback = await graph.aget_state(run_1)
            assert readback.values["visited"] == ["intake", "enrichment", "scoring"]
            results.append(
                Result(
                    "checkpoint_readback",
                    "PASS",
                    f"reopened SQLite file: visited={readback.values['visited']}",
                )
            )

            run_2 = {"configurable": {"thread_id": "APP-002:run-2"}}
            await graph.ainvoke({"visited": []}, run_2)
            fresh = await graph.aget_state(run_2)
            assert counts["intake_saw_prior_state"] == 0, "run 2 saw run 1's fields"
            assert fresh.values["visited"] == ["intake", "enrichment", "scoring"]
        results.append(
            Result(
                "new_thread_clean_state",
                "PASS",
                "same case_id on a new thread started with no failure and empty visited",
            )
        )
    return results


async def check_node_timeout() -> str:
    records: list[str] = []

    async def slow(state: State) -> State:
        status = "error"
        try:
            await asyncio.sleep(5)
            status = "success"
            return {"visited": ["slow"]}
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            records.append(status)

    graph = StateGraph(State)
    graph.add_node("slow", slow, timeout=0.2)
    graph.add_edge(START, "slow")
    graph.add_edge("slow", END)
    try:
        await graph.compile().ainvoke({"visited": []})
    except NodeTimeoutError as error:
        assert records == ["cancelled"], f"attempt records {records}"
        assert is_retryable(error)
        return f"NodeTimeoutError(kind={error.kind}); finally block wrote status='cancelled'"
    raise AssertionError("no NodeTimeoutError raised")


def fake_settings() -> Settings:
    return Settings(
        foundry_api_key="smoke-test-key",
        foundry_resource="smoke-test",
        openai_api_key="smoke-test-openai-key",
    )


def fake_adapter(handler: Callable[[httpx2.Request], httpx2.Response]):
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return build_foundry_adapter(fake_settings(), http_client=client)


def fake_messages_response(text: str) -> dict:
    return {
        "id": "msg_smoke",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 21,
            "output_tokens": 9,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


async def check_structured_output_error() -> str:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=fake_messages_response("this is not JSON"))

    usage: list[ModelUsage] = []
    try:
        await fake_adapter(handler).generate(Answer, PROMPT, record_usage=usage.append)
    except StructuredOutputError:
        assert usage and usage[0].input_tokens == 21 and usage[0].output_tokens == 9
        return "parsing_error set; usage (21 in / 9 out) recorded before StructuredOutputError"
    raise AssertionError("no StructuredOutputError raised")


async def check_request_shape() -> str:
    bodies: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=fake_messages_response('{"answer": 4}'))

    await fake_adapter(handler).generate(Answer, PROMPT, record_usage=lambda _: None)
    body = bodies[0]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["effort"] == "medium"
    assert "tool_choice" not in body and "tools" not in body
    sent_sampling = {"temperature", "top_p", "top_k"} & body.keys()
    assert not sent_sampling, f"sent {sent_sampling}"
    return "output_config.format=json_schema, effort=medium; no tools, tool_choice or temperature"


async def check_provider_errors() -> str:
    cases: dict[str, Callable[[httpx2.Request], httpx2.Response]] = {}
    error_body = {"type": "error", "error": {"type": "api_error", "message": "simulated"}}
    for status in (429, 500, 503, 529, 401, 404):
        cases[str(status)] = lambda request, s=status: httpx2.Response(s, json=error_body)

    def read_timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("simulated", request=request)

    def connect_error(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("simulated", request=request)

    cases["timeout"] = read_timeout
    cases["connection"] = connect_error

    lines = []
    for label, handler in cases.items():
        try:
            await fake_adapter(handler).generate(Answer, PROMPT, record_usage=lambda _: None)
            raise AssertionError(f"{label}: no error raised")
        except (ModelUnavailableError, ModelRequestError) as error:
            retry = "retry" if is_retryable(error) else "no retry"
            lines.append(f"{label}→{type(error).__name__} ({retry})")
            rejected = label in ("401", "404")
            assert isinstance(error, ModelRequestError) == rejected, f"{label} misclassified"
    return "; ".join(lines)


def fake_openai_response(text: str) -> dict:
    return {
        "id": "resp_smoke",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "incomplete_details": None,
        "model": "gpt-4o",
        "output": [
            {
                "type": "message",
                "id": "msg_smoke",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 21,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 9,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 30,
        },
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


async def check_fallback() -> str:
    models: list[str] = []

    def foundry(request: httpx2.Request) -> httpx2.Response:
        models.append(json.loads(request.content)["model"])
        return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded"}})

    def openai(request: httpx2.Request) -> httpx2.Response:
        models.append(json.loads(request.content)["model"])
        return httpx2.Response(200, json=fake_openai_response('{"answer": 4}'))

    adapter = build_model_adapter(
        fake_settings(),
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(foundry)),
        openai_http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(openai)),
    )
    usage: list[ModelUsage] = []
    answer = await adapter.generate(Answer, PROMPT, record_usage=usage.append)
    assert answer.answer == 4
    assert models == ["claude-opus-5", "gpt-4o"], f"calls {models}"
    assert [(u.model, u.outcome) for u in usage] == [
        ("claude-opus-5", "error_response"),
        ("gpt-4o", "response"),
    ], f"usage {usage}"
    return "Foundry 529 → OpenAI gpt-4o answered; both calls recorded under their own model"


# --- live checks ------------------------------------------------------------------------


def cost_text(usage: ModelUsage) -> str:
    price = PRICE_PER_MTOK.get(usage.model)
    if price is None:
        return "cost unknown (no price for this deployment name)"
    cost = (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000
    return f"~${cost:.5f}"


async def check_live_call() -> list[Result]:
    settings = Settings.from_env()
    callbacks = []
    langfuse_ready = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    if langfuse_ready:
        from langfuse.langchain import CallbackHandler

        callbacks.append(CallbackHandler())

    adapter = build_model_adapter(settings)
    usage: list[ModelUsage] = []

    async def stage(_: None) -> Answer:
        return await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    # A LangGraph node runs inside a run config like this one; the adapter picks it up.
    started = time.monotonic()
    answer = await RunnableLambda(stage).ainvoke(
        None, config={"callbacks": callbacks, "run_name": "smoke_live_call"}
    )
    elapsed_ms = (time.monotonic() - started) * 1000
    assert answer.answer == 4, f"answer {answer}"
    tokens = usage[0]
    cached = tokens.cache_read_tokens + tokens.cache_creation_tokens

    results = [
        Result(
            "live_structured_call",
            "PASS",
            f"answered by {tokens.model}, answer={answer.answer}, {elapsed_ms:.0f} ms, "
            f"{tokens.input_tokens} in / {tokens.output_tokens} out, {cost_text(tokens)}",
        ),
        Result(
            "cache_tokens_zero",
            "PASS" if cached == 0 else "FAIL",
            f"cache_read={tokens.cache_read_tokens}, cache_creation={tokens.cache_creation_tokens}",
        ),
    ]
    if langfuse_ready:
        from langfuse import get_client

        get_client().flush()
        results.append(Result("langfuse_callback", "PASS", "trace 'smoke_live_call' flushed"))
    else:
        results.append(
            Result("langfuse_callback", "SKIP", "LANGFUSE_PUBLIC_KEY / SECRET_KEY not set")
        )
    return results


async def check_live_fallback() -> Result:
    """Call the fallback model directly, so a wrong key or name shows up now, not in an outage."""
    settings = Settings.from_env()
    adapter = build_openai_adapter(settings)
    usage: list[ModelUsage] = []
    answer = await adapter.generate(Answer, PROMPT, record_usage=usage.append)
    assert answer.answer == 4, f"answer {answer}"
    return Result(
        "live_fallback_model",
        "PASS",
        f"{settings.fallback_model} answered {answer.answer}, "
        f"{usage[0].input_tokens} in / {usage[0].output_tokens} out, {cost_text(usage[0])}",
    )


# --- runner -----------------------------------------------------------------------------

OFFLINE_CHECKS: dict[str, Callable[[], Awaitable[str]]] = {
    "retry_predicate": check_retry_predicate,
    "node_attempt": check_node_attempt,
    "error_handler_escalates": check_error_handler_escalates,
    "reraise_is_technical_failure": check_reraise_is_technical_failure,
    "node_timeout": check_node_timeout,
    "structured_output_error": check_structured_output_error,
    "request_shape": check_request_shape,
    "provider_errors": check_provider_errors,
    "fallback": check_fallback,
}


async def run(live: bool) -> list[Result]:
    results = []
    for name, check in OFFLINE_CHECKS.items():
        try:
            results.append(Result(name, "PASS", await check()))
        except Exception as error:  # noqa: BLE001 - a smoke check reports, never crashes
            results.append(Result(name, "FAIL", f"{type(error).__name__}: {error}"))
    try:
        results.extend(await check_checkpoints())
    except Exception as error:  # noqa: BLE001
        results.append(Result("checkpoints", "FAIL", f"{type(error).__name__}: {error}"))

    live_names = (
        "live_structured_call",
        "cache_tokens_zero",
        "langfuse_callback",
        "live_fallback_model",
    )
    if not live:
        results.extend(Result(name, "SKIP", "run with --live") for name in live_names)
        return results
    try:
        results.extend(await check_live_call())
    except Exception as error:  # noqa: BLE001
        results.append(Result("live_structured_call", "FAIL", f"{type(error).__name__}: {error}"))
    try:
        results.append(await check_live_fallback())
    except Exception as error:  # noqa: BLE001
        results.append(Result("live_fallback_model", "FAIL", f"{type(error).__name__}: {error}"))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="also make one live Foundry call")
    args = parser.parse_args()
    load_dotenv()

    console = Console()
    packages = ("langgraph", "langgraph-checkpoint-sqlite", "langchain-anthropic", "anthropic")
    console.print(
        "Installed: " + ", ".join(f"{name} {version(name)}" for name in packages),
        highlight=False,
    )
    results = asyncio.run(run(args.live))

    table = Table(title="Phase 0 smoke checks", show_lines=False)
    table.add_column("Check")
    table.add_column("Result")
    table.add_column("Detail", overflow="fold")
    colours = {"PASS": "green", "FAIL": "red", "SKIP": "yellow"}
    for result in results:
        colour = colours[result.status]
        table.add_row(result.name, f"[{colour}]{result.status}[/{colour}]", result.detail)
    console.print(table)
    failed = sum(result.status == "FAIL" for result in results)
    console.print(f"{len(results)} checks: {failed} failed", highlight=False)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
