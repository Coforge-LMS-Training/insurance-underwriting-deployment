"""The deployed recommendation agent's entry point, and the local step that prepares its input.

    uv run python -m underwriting.deploy prepare APP-001 APP-002   # locally, up to risk scoring
    uv run python -m underwriting.deploy recommend APP-002         # in the container

`prepare` writes data/risk_scoring_outputs/{case_id}.json, which the image bundles; a case that
escalates first gets a result instead. `recommend` loads that file and runs only the
recommendation and the guardrail.

Output is JSON lines on stdout, which CloudWatch keeps: each agent attempt as it ends, then one
line per case with its outcome. Every line carries the case ID and run ID. Checkpoints and
results go under artifacts/, which in a container lasts only as long as the task.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from underwriting.agents.recommendation import LOCAL_PROMPT_VERSION, PROMPT_VERSION
from underwriting.config import Settings
from underwriting.errors import ConfigurationError
from underwriting.graph import (
    Dependencies,
    build_graph,
    build_recommendation_graph,
    open_checkpointer,
)
from underwriting.models import build_model_adapter
from underwriting.observability import AttemptRecord, Tracer
from underwriting.policy import load_policy
from underwriting.records import load_records
from underwriting.schemas import RecommendationInput
from underwriting.service import (
    RunRejectedError,
    load_recommendation_input,
    prepare_recommendation_input,
    recommendation_input_path,
    run_recommendation,
)

APPLICATIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "applications.json"
INPUTS_DIR = Path("data") / "risk_scoring_outputs"
ARTIFACTS = Path("artifacts")
RESULTS_DIR = ARTIFACTS / "results"
# argparse's exit status for a usage error.
USAGE_ERROR = 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="underwriting.deploy", description="The deployed recommendation agent."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Run cases up to risk scoring and save the recommendation input."
    )
    prepare.add_argument("case_ids", nargs="+", metavar="CASE_ID")
    recommend = commands.add_parser(
        "recommend", help="Run the recommendation and the guardrail on prepared cases."
    )
    recommend.add_argument("case_ids", nargs="+", metavar="CASE_ID")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if unknown := _unknown(args.command, args.case_ids):
        _log("rejected", error=unknown)
        return USAGE_ERROR
    # A local run reads .env; the container has none and gets its settings as variables.
    load_dotenv(Path(".env"))
    try:
        settings = Settings.from_env()
        return asyncio.run(_run(args.command, args.case_ids, settings))
    except (RunRejectedError, ConfigurationError) as error:
        _log("rejected", error=str(error))
        return 1


def _unknown(command: str, case_ids: list[str]) -> str | None:
    """Why some requested cases can't be run, or None when all can."""
    if command == "prepare":
        cases = json.loads(APPLICATIONS_PATH.read_text(encoding="utf-8"))["cases"]
        if unknown := [case_id for case_id in case_ids if case_id not in cases]:
            return f"Unknown case IDs {unknown}"
        return None
    if missing := [c for c in case_ids if not recommendation_input_path(INPUTS_DIR, c).exists()]:
        return f"No input in {INPUTS_DIR} for {missing}; prepare them first"
    return None


async def _run(command: str, case_ids: list[str], settings: Settings) -> int:
    policy, records = load_policy(), load_records()
    tracer = Tracer(write=_log_attempt)

    def deps_for(case_id: str) -> Dependencies:
        # A model per case: an injected fault applies to one case only.
        model = build_model_adapter(settings, case_id=case_id)
        return Dependencies(
            policy=policy,
            model=model,
            records=records,
            tracer=tracer,
            recommendation_prompt=recommendation_prompt(settings),
        )

    ARTIFACTS.mkdir(exist_ok=True)
    async with open_checkpointer(ARTIFACTS / "checkpoints.sqlite") as checkpointer:
        timeout = settings.node_timeout_s
        if command == "prepare":
            graph = build_graph(node_timeout_s=timeout, checkpointer=checkpointer)
            cases = json.loads(APPLICATIONS_PATH.read_text(encoding="utf-8"))["cases"]
            for case_id in case_ids:
                outcome = await prepare_recommendation_input(
                    case_id,
                    cases[case_id]["application"],
                    graph=graph,
                    deps=deps_for(case_id),
                    results_dir=RESULTS_DIR,
                    inputs_dir=INPUTS_DIR,
                )
                if isinstance(outcome, RecommendationInput):
                    _log_prepared(outcome)
                else:
                    _log("result", **outcome.model_dump(mode="json"))
            return 0
        graph = build_recommendation_graph(node_timeout_s=timeout, checkpointer=checkpointer)
        for case_id in case_ids:
            result = await run_recommendation(
                load_recommendation_input(INPUTS_DIR, case_id),
                graph=graph,
                deps=deps_for(case_id),
                results_dir=RESULTS_DIR,
            )
            _log("result", **result.model_dump(mode="json"))
    return 0


def recommendation_prompt(settings: Settings) -> str:
    """The local-model prompt on-prem; Claude keeps the prompt it was evaluated with."""
    return LOCAL_PROMPT_VERSION if settings.provider == "ollama" else PROMPT_VERSION


def _log_attempt(record: AttemptRecord) -> None:
    _log("attempt", **record.model_dump(mode="json"))


def _log_prepared(prepared: RecommendationInput) -> None:
    assessment = prepared.risk_assessment
    _log(
        "prepared",
        case_id=prepared.case_id,
        run_id=prepared.source_run_id,
        score_min=assessment.score_min,
        score_max=assessment.score_max,
        path=str(recommendation_input_path(INPUTS_DIR, prepared.case_id)),
    )


def _log(event: str, **fields: Any) -> None:
    # Flushed at once: a task that stops still leaves every line it wrote.
    print(json.dumps({"event": event, **fields}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
