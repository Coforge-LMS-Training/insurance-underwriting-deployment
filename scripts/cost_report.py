"""Cost and latency per case, from the JSONL attempt records and the saved run results.

    uv run python scripts/cost_report.py              # APP-001, APP-002 and APP-003
    uv run python scripts/cost_report.py APP-002

For each case it reports the latest run: every model call priced at its model's rate, and the
run's own measured duration. It writes report/generated/cost_table.tex (report section 6) and
prints the same numbers in the terminal. Numbers go from the traces into the report, never by hand.
"""

import argparse
import statistics
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.console import Console
from rich.table import Table

from underwriting.errors import InjectedTimeout
from underwriting.models import ModelUsage
from underwriting.observability import AttemptRecord
from underwriting.service import RunResult

# USD per million tokens (input, output, cached input), keyed by the model that answered.
# Foundry bills Anthropic's standard rates for a Global deployment; US Data Zone costs 1.1x.
# Prompt caching is disabled for Claude, so it has no cached input price; GPT models cache long
# prompts on their own, and the cached tokens are billed at a lower rate.
PRICES_PER_MTOK: dict[str, tuple[float, float, float | None]] = {
    "claude-opus-5": (5.00, 25.00, None),
    "us.openai.gpt-6.2-sol": (2.20, 11.00, 0.11),
    "gpt-4o": (2.50, 10.00, 1.25),
}
PRICING_SOURCE = (
    "platform.claude.com pricing, Claude in Microsoft Foundry, checked 2026-12-02; "
    "AWS Price List, Amazon Bedrock in us-east-1, checked 2026-12-10; "
    "openai.com API pricing, checked 2026-12-04"
)
DEFAULT_CASES = ["APP-001", "APP-002", "APP-003"]
ARTIFACTS = Path("artifacts")

# measured: every model call reported its tokens. unknown: a call failed without reporting them
# (an error response or no response, including a primary call before its fallback) or an
# attempt was cancelled first, so the cost shown is a lower bound.
CostLabel = Literal["measured", "unknown"]
UNREPORTED = "unreported"


class CostReportError(Exception):
    """The traces or results can't be priced: missing, invalid, or outside the formula."""


class CostRun(BaseModel):
    """The saved result fields needed for cost and latency, independent of memo versions."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    case_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    started_at: datetime
    duration_ms: float = Field(ge=0, allow_inf_nan=False)


class CallCost(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage: str
    attempt: int
    model: str
    # None when the call reported no usage.
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


class CaseCost(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    run_id: str
    calls: list[CallCost]
    cost_usd: float
    label: CostLabel
    input_tokens: int
    output_tokens: int
    latency_ms: float


class Summary(BaseModel):
    model_config = ConfigDict(frozen=True)

    mean_cost_usd: float
    min_cost_usd: float
    max_cost_usd: float
    mean_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    label: CostLabel


def call_cost_usd(usage: ModelUsage) -> float | None:
    """(uncached input x input price + cached input x cached price + output x output price)
    / 1,000,000 (PLAN.md §7).

    None when the call reported no usage: its cost is unknown, not zero.
    """
    if usage.model not in PRICES_PER_MTOK:
        raise CostReportError(f"No price for model {usage.model!r}; add it to PRICES_PER_MTOK")
    input_price, output_price, cached_price = PRICES_PER_MTOK[usage.model]
    if usage.cache_creation_tokens or (usage.cache_read_tokens and cached_price is None):
        raise CostReportError(f"{usage.model} reported cache tokens, which have no price here")
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    cached = usage.cache_read_tokens
    return (
        (usage.input_tokens - cached) * input_price
        + cached * (cached_price or 0)
        + usage.output_tokens * output_price
    ) / 1_000_000


def case_cost(run: CostRun | RunResult, attempts: Sequence[AttemptRecord]) -> CaseCost:
    """The run's cost from its attempts, including failed ones, and its measured latency."""
    # A run ID is unique only within its case: the thread is {case_id}:{run_id}.
    own = [a for a in attempts if (a.case_id, a.run_id) == (run.case_id, run.run_id)]
    if not own:
        raise CostReportError(f"No attempt records for {run.case_id} run {run.run_id}")
    calls = [
        CallCost(
            stage=attempt.stage,
            attempt=attempt.attempt,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=call_cost_usd(usage),
        )
        for attempt in own
        for usage in attempt.usage
    ]
    # A successful attempt without usage made no model call; a failed one may have, unless
    # its failure was injected, which is raised before any model is called.
    unreported = any(call.cost_usd is None for call in calls) or any(
        attempt.status != "success"
        and not attempt.usage
        and attempt.error_type != InjectedTimeout.__name__
        for attempt in own
    )
    return CaseCost(
        case_id=run.case_id,
        run_id=run.run_id,
        calls=calls,
        cost_usd=sum(call.cost_usd or 0 for call in calls),
        label="unknown" if unreported else "measured",
        input_tokens=sum(call.input_tokens or 0 for call in calls),
        output_tokens=sum(call.output_tokens or 0 for call in calls),
        latency_ms=run.duration_ms,
    )


def latest_runs(results_dir: Path, case_ids: Sequence[str]) -> list[CostRun]:
    """Each case's most recent saved result, in the order the cases were given."""
    runs = []
    for case_id in case_ids:
        results = [_load_result(path) for path in sorted((results_dir / case_id).glob("*.json"))]
        if not results:
            raise CostReportError(f"No saved result for {case_id} in {results_dir}")
        runs.append(max(results, key=lambda run: run.started_at))
    return runs


def summarize(cases: Sequence[CaseCost]) -> Summary:
    costs = [case.cost_usd for case in cases]
    latencies = [case.latency_ms for case in cases]
    return Summary(
        mean_cost_usd=statistics.fmean(costs),
        min_cost_usd=min(costs),
        max_cost_usd=max(costs),
        mean_latency_ms=statistics.fmean(latencies),
        min_latency_ms=min(latencies),
        max_latency_ms=max(latencies),
        label="unknown" if any(case.label == "unknown" for case in cases) else "measured",
    )


def latex_table(cases: Sequence[CaseCost], summary: Summary) -> str:
    """Two tables for report section 6: cost and latency per case, then every model call."""
    case_rows = [
        f"{case.case_id} & {case.run_id[:8]} & {len(case.calls)} & {case.input_tokens} & "
        f"{case.output_tokens} & {_usd(case.cost_usd)} & {case.label} & "
        f"{_seconds(case.latency_ms)} \\\\"
        for case in cases
    ]
    call_rows = [
        f"{case.case_id} & {_tex(call.stage)} & {call.attempt} & {_tex(call.model)} & "
        f"{_count(call.input_tokens)} & {_count(call.output_tokens)} & {_usd(call.cost_usd)} \\\\"
        for case in cases
        for call in case.calls
    ]
    lines = [
        "% Generated by scripts/cost_report.py from the JSONL traces; do not edit by hand.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrlr}",
        r"\hline",
        r"Case & Run & Calls & Input tokens & Output tokens & Cost & Label & Latency (s) \\",
        r"\hline",
        *case_rows,
        r"\hline",
        f"Mean & & & & & {_usd(summary.mean_cost_usd)} & {summary.label} & "
        f"{_seconds(summary.mean_latency_ms)} \\\\",
        f"Range & & & & & {_usd(summary.min_cost_usd)}--{_usd(summary.max_cost_usd)} & & "
        f"{_seconds(summary.min_latency_ms)}--{_seconds(summary.max_latency_ms)} \\\\",
        r"\hline",
        r"\end{tabular}",
        f"\\caption{{Cost and end-to-end latency of each case's latest run. Prices: "
        f"{_tex(PRICING_SOURCE)}. Measured: every model call reported its tokens; unknown: a "
        r"call or attempt ended without reporting them, so the cost shown is a lower bound.}",
        r"\label{tab:cost-per-case}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrlrrr}",
        r"\hline",
        r"Case & Stage & Attempt & Model & Input tokens & Output tokens & Cost \\",
        r"\hline",
        *call_rows,
        r"\hline",
        r"\end{tabular}",
        r"\caption{Every model call of those runs, including calls of failed attempts.}",
        r"\label{tab:cost-per-call}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def load_attempts(path: Path) -> list[AttemptRecord]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [AttemptRecord.model_validate_json(line) for line in lines if line.strip()]
    except (OSError, ValidationError) as error:
        raise CostReportError(f"Can't read attempt records from {path}: {error}") from error


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cost and latency per case, from the traces.")
    parser.add_argument("case_ids", nargs="*", metavar="CASE_ID", default=DEFAULT_CASES)
    parser.add_argument("--traces", type=Path, default=ARTIFACTS / "traces.jsonl")
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--output", type=Path, default=Path("report/generated/cost_table.tex"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        attempts = load_attempts(args.traces)
        cases = [case_cost(run, attempts) for run in latest_runs(args.results, args.case_ids)]
    except CostReportError as error:
        Console(stderr=True).print(str(error))
        return 1
    summary = summarize(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(latex_table(cases, summary), encoding="utf-8")
    _print(Console(), cases, summary)
    print(f"Wrote {args.output}")
    return 0


def _print(console: Console, cases: Sequence[CaseCost], summary: Summary) -> None:
    calls = Table("Case", "Stage", "Attempt", "Model", "In", "Out", "Cost", title="Model calls")
    for case in cases:
        for call in case.calls:
            calls.add_row(
                case.case_id,
                call.stage,
                str(call.attempt),
                call.model,
                _count(call.input_tokens),
                _count(call.output_tokens),
                _usd(call.cost_usd, latex=False),
            )
    per_case = Table("Case", "Calls", "In", "Out", "Cost", "Label", "Latency", title="Cases")
    for case in cases:
        per_case.add_row(
            case.case_id,
            str(len(case.calls)),
            str(case.input_tokens),
            str(case.output_tokens),
            _usd(case.cost_usd, latex=False),
            case.label,
            f"{_seconds(case.latency_ms)} s",
        )
    console.print(calls, per_case)
    console.print(
        f"Mean {_usd(summary.mean_cost_usd, latex=False)} ({summary.label}), "
        f"range {_usd(summary.min_cost_usd, latex=False)} to "
        f"{_usd(summary.max_cost_usd, latex=False)}; latency mean "
        f"{_seconds(summary.mean_latency_ms)} s, range {_seconds(summary.min_latency_ms)} to "
        f"{_seconds(summary.max_latency_ms)} s.",
        f"Prices: {PRICING_SOURCE}.",
        sep="\n",
    )


def _load_result(path: Path) -> CostRun:
    try:
        # Historical memo schemas differ, but the cost report never reads memo contents.
        return CostRun.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise CostReportError(f"Can't read result {path}: {error}") from error


def _usd(value: float | None, *, latex: bool = True) -> str:
    if value is None:
        return UNREPORTED
    dollar = r"\$" if latex else "$"
    return f"{dollar}{value:.4f}"


def _count(tokens: int | None) -> str:
    return UNREPORTED if tokens is None else str(tokens)


def _seconds(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.2f}"


def _tex(text: str) -> str:
    for char in "&%$#_{}":
        text = text.replace(char, f"\\{char}")
    return text


if __name__ == "__main__":
    sys.exit(main())
