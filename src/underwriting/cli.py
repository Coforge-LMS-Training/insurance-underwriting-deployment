"""Command line: run cases by ID, or resume a stopped run, and print each agent's trace.

    uv run underwriting run APP-001 APP-002
    uv run underwriting resume APP-002 <run_id>

Attempt records go to artifacts/traces.jsonl, checkpoints to artifacts/checkpoints.sqlite and
results to artifacts/results/{case_id}/{run_id}.json. Langfuse is used when its keys are set.
"""

import argparse
import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, is_langfuse_span
from langfuse.langchain import CallbackHandler
from rich.console import Console, Group, RenderableType
from rich.highlighter import JSONHighlighter
from rich.json import JSON
from rich.panel import Panel
from rich.text import Text

from underwriting.agents.recommendation import prompt_version_for
from underwriting.config import Settings
from underwriting.errors import ConfigurationError
from underwriting.graph import Dependencies, build_graph, open_checkpointer
from underwriting.models import build_model_adapter
from underwriting.models.faults import FaultInjectingAdapter
from underwriting.observability import AttemptRecord, Tracer, jsonl_writer
from underwriting.policy import load_policy
from underwriting.records import load_records
from underwriting.service import (
    RunRejectedError,
    RunResult,
    process_application,
    result_path,
    resume_run,
)

APPLICATIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "applications.json"
ARTIFACTS = Path("artifacts")
RESULTS_DIR = ARTIFACTS / "results"
_JSON_COLOURS = JSONHighlighter()
# argparse's exit status for a usage error.
USAGE_ERROR = 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="underwriting", description="Restaurant BOP underwriting pipeline."
    )
    display = argparse.ArgumentParser(add_help=False)
    display.add_argument(
        "--full", action="store_true", help="print each agent's input and output in full"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", parents=[display], help="Run cases by ID, each with a new run_id."
    )
    run.add_argument("case_ids", nargs="+", metavar="CASE_ID")
    resume = commands.add_parser(
        "resume", parents=[display], help="Finish a run stopped by a technical failure."
    )
    resume.add_argument("case_id", metavar="CASE_ID")
    resume.add_argument("run_id", metavar="RUN_ID")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    errors = Console(stderr=True)
    cases = json.loads(APPLICATIONS_PATH.read_text(encoding="utf-8"))["cases"]
    requested = args.case_ids if args.command == "run" else [args.case_id]
    if unknown := [case_id for case_id in requested if case_id not in cases]:
        errors.print(f"Unknown case IDs {unknown}; known cases: {list(cases)}")
        return USAGE_ERROR

    load_dotenv(Path(".env"))
    try:
        settings = Settings.from_env()
    except ConfigurationError as error:
        errors.print(str(error))
        return 1
    langfuse = langfuse_from_env(os.environ)
    # The handler on the model, not the graph, adds each model call under its agent; the
    # public key ties it to the client above.
    callbacks: list[BaseCallbackHandler] | None = (
        [CallbackHandler(public_key=os.environ["LANGFUSE_PUBLIC_KEY"])] if langfuse else None
    )
    try:
        return asyncio.run(_run(args, cases, settings, langfuse, callbacks))
    # A missing key is found only when a case's model is built, inside the run.
    except (RunRejectedError, ConfigurationError) as error:
        errors.print(str(error))
        return 1
    finally:
        # Langfuse sends spans in the background; flush so the last run's trace isn't lost.
        if langfuse is not None:
            langfuse.flush()


def langfuse_from_env(env: Mapping[str, str]) -> Langfuse | None:
    """A Langfuse client when both keys are set; without them, runs are traced to JSONL only."""
    public_key, secret_key = env.get("LANGFUSE_PUBLIC_KEY"), env.get("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        return None
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=env.get("LANGFUSE_BASE_URL") or env.get("LANGFUSE_HOST"),
        # Drops the provider SDKs' own spans, which duplicate the model call.
        should_export_span=is_langfuse_span,
    )


async def _run(
    args: argparse.Namespace,
    cases: dict[str, Any],
    settings: Settings,
    langfuse: Langfuse | None,
    callbacks: list[BaseCallbackHandler] | None,
) -> int:
    attempts: list[AttemptRecord] = []
    write_jsonl = jsonl_writer(ARTIFACTS / "traces.jsonl")

    def record(attempt: AttemptRecord) -> None:
        write_jsonl(attempt)
        attempts.append(attempt)

    console = Console()
    policy, records, tracer = load_policy(), load_records(), Tracer(write=record, langfuse=langfuse)

    def deps_for(case_id: str) -> Dependencies:
        # A model per case: an injected fault applies to one case only, and a transient
        # fault's count of failures starts again for each run.
        model = build_model_adapter(settings, case_id=case_id, callbacks=callbacks)
        if isinstance(model, FaultInjectingAdapter):
            console.print(Text(_fault_notice(settings, case_id), style="bold yellow"))
        return Dependencies(
            policy=policy,
            model=model,
            records=records,
            tracer=tracer,
            recommendation_prompt=prompt_version_for(settings.provider),
        )

    ARTIFACTS.mkdir(exist_ok=True)
    async with open_checkpointer(ARTIFACTS / "checkpoints.sqlite") as checkpointer:
        graph = build_graph(node_timeout_s=settings.node_timeout_s, checkpointer=checkpointer)
        if args.command == "resume":
            result = await resume_run(
                args.case_id,
                args.run_id,
                graph=graph,
                deps=deps_for(args.case_id),
                results_dir=RESULTS_DIR,
            )
            _print(console, result, attempts, full=args.full)
            return 0
        # One case at a time, printed as soon as it finishes.
        for case_id in args.case_ids:
            result = await process_application(
                case_id,
                cases[case_id]["application"],
                graph=graph,
                deps=deps_for(case_id),
                results_dir=RESULTS_DIR,
            )
            _print(console, result, attempts, full=args.full)
    return 0


def _fault_notice(settings: Settings, case_id: str) -> str:
    if settings.fault_mode == "transient":
        failures = f"its first {settings.fault_failures} risk scoring calls time out"
        return f"Fault injection (transient): {case_id}, {failures}, then the call goes through"
    return f"Fault injection (persistent): every {case_id} risk scoring call times out"


def _print(
    console: Console, result: RunResult, attempts: Sequence[AttemptRecord], *, full: bool
) -> None:
    console.print(render_run(result, attempts, full=full))
    console.print(f"Saved {result_path(RESULTS_DIR, result.case_id, result.run_id)}\n")


def render_run(
    result: RunResult, attempts: Sequence[AttemptRecord], *, full: bool = False
) -> RenderableType:
    """One panel per agent attempt of this run, in order, then the run's outcome.

    Compact by default: each field the agent received or produced starts on its own line and
    wraps at the panel's edge, so nothing is cut. `full` prints indented JSON instead.
    """
    # A run ID is unique only within its case: the thread is {case_id}:{run_id}.
    own = (a for a in attempts if (a.case_id, a.run_id) == (result.case_id, result.run_id))
    panels = (_attempt_panel(attempt, full=full) for attempt in own)
    return Group(*panels, _outcome_panel(result))


def _attempt_panel(attempt: AttemptRecord, *, full: bool) -> Panel:
    body: list[RenderableType] = [Text("Received", style="bold"), _data(attempt.input, full)]
    if attempt.status == "success":
        body += [Text("Produced", style="bold"), _data(attempt.output, full)]
    elif attempt.status == "cancelled":
        body.append(Text("Cancelled by the node timeout", style="red"))
    else:
        body.append(Text(f"{attempt.error_type}: {attempt.error_message}", style="red"))
    return Panel(
        Group(*body),
        title=f"{attempt.stage} · attempt {attempt.attempt}",
        subtitle=f"{attempt.status} · {attempt.duration_ms:.0f} ms · {_tokens(attempt)}",
        border_style="green" if attempt.status == "success" else "red",
    )


def _data(value: Any, full: bool) -> RenderableType:
    if full:
        return JSON.from_data(value)
    if not isinstance(value, dict):
        return _line(_json(value))
    return Group(*(_line(f"{_json(key)}: {_json(item)}") for key, item in value.items()))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _line(text: str) -> Text:
    """One indented field, wrapped at the panel's edge: a trace is evidence, so nothing is cut."""
    return _JSON_COLOURS(Text(f"  {text}", overflow="fold"))


def _tokens(attempt: AttemptRecord) -> str:
    if not attempt.usage:
        # The stage made no call, or the call was cancelled: unknown, not zero.
        return "no model usage reported"
    reported = [usage for usage in attempt.usage if usage.reported]
    input_tokens = sum(usage.input_tokens or 0 for usage in reported)
    output_tokens = sum(usage.output_tokens or 0 for usage in reported)
    text = f"{input_tokens} in / {output_tokens} out tokens"
    if unreported := len(attempt.usage) - len(reported):
        text += f" + {unreported} call{'s' if unreported > 1 else ''} with usage unreported"
    return text


def _outcome_panel(result: RunResult) -> Panel:
    lines: list[str] = []
    final = result.final_recommendation
    if final is not None:
        proposal = final.recommendation
        lines.append(f"Decision: {final.decision}")
        if final.guardrail_findings:
            # The proposal's headline names the decision the guardrail rejected.
            lines += [
                f"Headline: {final.decision.capitalize()}: the guardrail rejected the proposal",
                f"Proposed: {proposal.headline}",
            ]
        else:
            lines.append(f"Headline: {proposal.headline}")
        # Code checks what the memo cites, not whether the model's sentence is true.
        lines.append(f"Summary (model-written, unverified): {proposal.memo.summary}")
        lines.append(f"Reasons: {', '.join(proposal.reason_codes) or 'none'}")
        lines += [f"Request: {request.request}" for request in proposal.information_requests]
        lines += [
            f"Guardrail: {finding.check}: {finding.detail}" for finding in final.guardrail_findings
        ] or ["Guardrail: all checks passed"]
    else:
        lines.append(f"Escalated: {result.escalation_reason}")
        lines += [
            f"Application field {issue.field}: {issue.problem} ({issue.detail})"
            for issue in result.validation_issues
        ]
        lines += [f"Missing record: {source}" for source in result.missing_sources]
        if result.failure is not None:
            failure = result.failure
            lines.append(f"Failed stage: {failure.stage} ({failure.error_type}: {failure.message})")
    assessment = result.risk_assessment
    if assessment is not None:
        low, high = assessment.score_min, assessment.score_max
        lines.append(f"Score: {low}" if low == high else f"Score: {low}-{high}")
    lines += [f"Run: {result.run_id}", f"Duration: {result.duration_ms:.0f} ms"]
    # Text, not markup: a headline or error message may contain square brackets.
    return Panel(Text("\n".join(lines)), title=f"{result.case_id} · {result.status}")
