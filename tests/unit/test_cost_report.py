"""The cost report: prices each model call in the JSONL records and measures each case's latency.

Expected costs follow PLAN.md Section 7: (input_tokens x input_price + output_tokens x
output_price) / 1,000,000, with Opus 5 at $5 / $25 and gpt-4o at $2.50 / $10 per million tokens;
gpt-4o's cached input tokens at $1.25.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from scripts.cost_report import (
    PRICING_SOURCE,
    CostReportError,
    call_cost_usd,
    case_cost,
    latest_runs,
    latex_table,
    main,
    summarize,
)
from underwriting.models import ModelUsage
from underwriting.observability import AttemptRecord, jsonl_writer
from underwriting.schemas import MemoPoint
from underwriting.service import RunResult, result_path

START = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
# (2,000 x $5 + 500 x $25) / 1,000,000
OPUS_2000_IN_500_OUT = 0.0225
OPUS = ModelUsage(model="claude-opus-5", input_tokens=2000, output_tokens=500)
# (2,000 x $2.50 + 500 x $10) / 1,000,000
GPT_4O = ModelUsage(model="gpt-4o", input_tokens=2000, output_tokens=500)
# A primary call that timed out: it may have been billed, but reported no tokens.
OPUS_UNREPORTED = ModelUsage(
    model="claude-opus-5", outcome="no_response", input_tokens=None, output_tokens=None
)


def _attempt(
    stage: str = "intake",
    *,
    attempt: int = 1,
    status: str = "success",
    usage: list[ModelUsage] | None = None,
    case_id: str = "APP-002",
    run_id: str = "run-1",
    duration_ms: float = 1000.0,
) -> AttemptRecord:
    return AttemptRecord(
        case_id=case_id,
        run_id=run_id,
        thread_id=f"{case_id}:{run_id}",
        trace_id=None,
        stage=stage,
        attempt=attempt,
        started_at=START,
        ended_at=START + timedelta(milliseconds=duration_ms),
        duration_ms=duration_ms,
        status=status,
        input={},
        prompt_version=f"{stage}_v1",
        usage=[OPUS] if usage is None else usage,
    )


def _run(
    case_id: str = "APP-002",
    run_id: str = "run-1",
    *,
    duration_ms: float = 12_000.0,
    started_at: datetime = START,
) -> RunResult:
    return RunResult(
        case_id=case_id,
        run_id=run_id,
        thread_id=f"{case_id}:{run_id}",
        trace_id=None,
        policy_version="v1",
        status="decided",
        risk_assessment=None,
        final_recommendation=None,
        escalation_reason=None,
        failure=None,
        started_at=started_at,
        duration_ms=duration_ms,
    )


# Four successful agent attempts, one model call each.
FULL_RUN = [_attempt(stage) for stage in ("intake", "enrichment", "risk_scoring", "recommendation")]
INTAKE, ENRICHMENT, RISK_SCORING, RECOMMENDATION = FULL_RUN
# Risk scoring's primary timed out and the fallback answered, within one successful attempt.
FALLBACK_RUN = [
    INTAKE,
    ENRICHMENT,
    _attempt("risk_scoring", usage=[OPUS_UNREPORTED, GPT_4O]),
    RECOMMENDATION,
]


def _retried_risk_scoring(first_status: str, first_usage: list[ModelUsage]) -> list[AttemptRecord]:
    """A run whose risk scoring fails once, then succeeds on attempt 2."""
    first = _attempt("risk_scoring", status=first_status, usage=first_usage)
    return [INTAKE, ENRICHMENT, first, _attempt("risk_scoring", attempt=2), RECOMMENDATION]


def _save(results_dir, run: RunResult) -> None:
    path = result_path(results_dir, run.case_id, run.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(), encoding="utf-8")


def _artifacts(tmp_path, case_ids=("APP-001", "APP-002", "APP-003")) -> list[str]:
    """Traces and results for one run of each case; returns the report's path arguments."""
    write = jsonl_writer(tmp_path / "traces.jsonl")
    for case_id in case_ids:
        _save(tmp_path / "results", _run(case_id))
        for record in FULL_RUN:
            write(record.model_copy(update={"case_id": case_id}))
    return [
        "--traces",
        str(tmp_path / "traces.jsonl"),
        "--results",
        str(tmp_path / "results"),
        "--output",
        str(tmp_path / "generated" / "cost_table.tex"),
    ]


# Pricing one call (PLAN.md Section 7)


def test_call_cost_opus_is_priced_per_million_input_and_output_tokens():
    assert call_cost_usd(OPUS) == pytest.approx(OPUS_2000_IN_500_OUT)


def test_call_cost_fallback_model_is_priced_at_its_own_rate():
    assert call_cost_usd(GPT_4O) == pytest.approx(0.01)


def test_call_cost_openai_cached_input_is_priced_at_the_cached_rate():
    # OpenAI caches long prompts on its own: 1,000 of the 2,000 input tokens were cached.
    # (1,000 x $2.50 + 1,000 x $1.25 + 500 x $10) / 1,000,000
    usage = GPT_4O.model_copy(update={"cache_read_tokens": 1000})

    assert call_cost_usd(usage) == pytest.approx(0.00875)


def test_call_cost_unreported_usage_has_no_cost():
    assert call_cost_usd(OPUS_UNREPORTED) is None


def test_call_cost_unpriced_model_raises():
    # Never guess a price: an unknown deployment name stops the report.
    usage = ModelUsage(model="claude-unknown", input_tokens=10, output_tokens=2)

    with pytest.raises(CostReportError):
        call_cost_usd(usage)


@pytest.mark.parametrize(
    "cache_counts",
    [{"cache_read_tokens": 100}, {"cache_creation_tokens": 100}],
    ids=["cache_read", "cache_creation"],
)
def test_call_cost_cache_tokens_raise_because_caching_is_disabled(cache_counts):
    # Cache tokens have their own prices; the formula is complete only while they are zero.
    usage = OPUS.model_copy(update=cache_counts)

    with pytest.raises(CostReportError):
        call_cost_usd(usage)


# One case's cost and latency


def test_case_cost_sums_every_call_of_the_run():
    cost = case_cost(_run(), FULL_RUN)

    assert cost.cost_usd == pytest.approx(4 * OPUS_2000_IN_500_OUT)


def test_case_cost_counts_a_failed_attempts_billed_call():
    # An output that fails parsing is still billed, so a retried stage costs both calls.
    attempts = _retried_risk_scoring("error", [OPUS])

    cost = case_cost(_run(), attempts)

    assert cost.cost_usd == pytest.approx(5 * OPUS_2000_IN_500_OUT)


def test_case_cost_stage_without_a_model_call_costs_nothing():
    # Enrichment makes no call when the business has no claims to read (APP-001).
    attempts = [_attempt("intake"), _attempt("enrichment", usage=[])]

    cost = case_cost(_run(), attempts)

    assert cost.cost_usd == pytest.approx(OPUS_2000_IN_500_OUT)


def test_case_cost_with_every_call_reported_is_measured():
    assert case_cost(_run(), FULL_RUN).label == "measured"


@pytest.mark.parametrize("status", ["cancelled", "error"])
def test_case_cost_attempt_ending_without_reported_usage_is_unknown(status):
    # A call cut off by a timeout reports no usage: its cost is unknown, not zero.
    attempts = _retried_risk_scoring(status, [])

    assert case_cost(_run(), attempts).label == "unknown"


def test_case_cost_injected_fault_without_usage_stays_measured():
    # An injected timeout is raised before any model call, so nothing went unreported.
    injected = _attempt("risk_scoring", status="error", usage=[]).model_copy(
        update={"error_type": "InjectedTimeout"}
    )
    attempts = [INTAKE, ENRICHMENT, injected, _attempt("risk_scoring", attempt=2), RECOMMENDATION]

    assert case_cost(_run(), attempts).label == "measured"


def test_case_cost_response_without_reported_usage_is_unknown():
    no_usage = ModelUsage(model="gpt-4o", input_tokens=None, output_tokens=None)

    attempts = _retried_risk_scoring("error", [no_usage])

    assert case_cost(_run(), attempts).label == "unknown"


def test_case_cost_with_an_unreported_fallback_primary_call_is_unknown():
    assert case_cost(_run(), FALLBACK_RUN).label == "unknown"


def test_case_cost_lists_the_unreported_primary_call_and_its_fallback():
    cost = case_cost(_run(), FALLBACK_RUN)

    assert [(c.stage, c.model, c.cost_usd is None) for c in cost.calls[2:4]] == [
        ("risk_scoring", "claude-opus-5", True),
        ("risk_scoring", "gpt-4o", False),
    ]


def test_case_cost_with_an_unreported_call_is_the_known_lower_bound():
    cost = case_cost(_run(), FALLBACK_RUN)

    assert cost.cost_usd == pytest.approx(3 * OPUS_2000_IN_500_OUT + 0.01)


def test_case_cost_counts_input_and_output_tokens():
    cost = case_cost(_run(), FULL_RUN)

    assert (cost.input_tokens, cost.output_tokens) == (8000, 2000)


def test_case_cost_lists_each_call_with_its_stage_attempt_and_model():
    attempts = [_attempt("intake", status="error"), _attempt("intake", attempt=2, usage=[GPT_4O])]

    cost = case_cost(_run(), attempts)

    assert [(c.stage, c.attempt, c.model) for c in cost.calls] == [
        ("intake", 1, "claude-opus-5"),
        ("intake", 2, "gpt-4o"),
    ]


def test_case_cost_ignores_another_runs_attempts():
    attempts = [*FULL_RUN, _attempt("intake", run_id="run-2")]  # a later run of the same case

    cost = case_cost(_run(), attempts)

    assert len(cost.calls) == 4


def test_case_cost_ignores_another_cases_attempts_with_the_same_run_id():
    attempts = [*FULL_RUN, _attempt("intake", case_id="APP-001")]

    cost = case_cost(_run(), attempts)

    assert len(cost.calls) == 4


def test_case_cost_latency_is_the_runs_measured_duration():
    # Measured once for the whole case, not summed from the attempts (1,000 ms each here).
    cost = case_cost(_run(duration_ms=12_345.0), FULL_RUN)

    assert cost.latency_ms == 12_345.0


def test_case_cost_run_without_attempt_records_raises():
    with pytest.raises(CostReportError):
        case_cost(_run(), [_attempt(run_id="run-2")])


# Choosing the run to report for each case


def test_latest_runs_picks_each_cases_most_recent_run(tmp_path):
    _save(tmp_path, _run(run_id="older", started_at=START))
    _save(tmp_path, _run(run_id="newer", started_at=START + timedelta(hours=1)))

    runs = latest_runs(tmp_path, ["APP-002"])

    assert [run.run_id for run in runs] == ["newer"]


def _legacy_result(run: RunResult) -> dict:
    saved = run.model_dump(mode="json")
    # Old recommendations had points with text and codes, but no source_ids.
    saved["final_recommendation"] = {
        "decision": "refer",
        "recommendation": {
            "decision": "refer",
            "headline": "Refer: prior claim",
            "reason_codes": ["PRIOR_LOSSES"],
            "uncertainty_reasons": [],
            "information_requests": [],
            "memo": {
                "summary": "A prior claim needs review.",
                "points": [{"text": "A prior loss occurred.", "codes": ["PRIOR_LOSSES"]}],
            },
        },
        "guardrail_findings": [],
    }
    return saved


def test_latest_runs_reads_a_legacy_memo_without_source_ids(tmp_path):
    run = _run()
    path = result_path(tmp_path, run.case_id, run.run_id)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_legacy_result(run)), encoding="utf-8")

    selected = latest_runs(tmp_path, ["APP-002"])

    assert (selected[0].run_id, selected[0].duration_ms) == ("run-1", 12_000.0)


def test_latest_runs_selects_a_new_run_even_when_an_older_memo_has_no_source_ids(tmp_path):
    older = _run(run_id="older")
    path = result_path(tmp_path, older.case_id, older.run_id)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_legacy_result(older)), encoding="utf-8")
    _save(tmp_path, _run(run_id="newer", started_at=START + timedelta(hours=1)))

    assert [run.run_id for run in latest_runs(tmp_path, ["APP-002"])] == ["newer"]


def test_latest_runs_rejects_a_result_without_duration(tmp_path):
    run = _run()
    saved = run.model_dump(mode="json", exclude={"duration_ms"})
    path = result_path(tmp_path, run.case_id, run.run_id)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(CostReportError):
        latest_runs(tmp_path, ["APP-002"])


def test_legacy_result_support_does_not_allow_model_points_without_source_ids():
    with pytest.raises(ValidationError):
        MemoPoint.model_validate({"text": "A prior loss.", "codes": ["PRIOR_LOSSES"]})


def test_latest_runs_keeps_the_requested_case_order(tmp_path):
    for case_id in ("APP-001", "APP-002", "APP-003"):
        _save(tmp_path, _run(case_id))

    runs = latest_runs(tmp_path, ["APP-003", "APP-001"])

    assert [run.case_id for run in runs] == ["APP-003", "APP-001"]


def test_latest_runs_case_without_a_result_raises(tmp_path):
    with pytest.raises(CostReportError):
        latest_runs(tmp_path, ["APP-002"])


# Mean and range across the cases


def _three_cases():
    durations = {"APP-001": 7_000.0, "APP-002": 14_000.0, "APP-003": 12_000.0}
    calls = {"APP-001": 2, "APP-002": 4, "APP-003": 3}
    return [
        case_cost(
            _run(case_id, duration_ms=durations[case_id]),
            [r.model_copy(update={"case_id": case_id}) for r in FULL_RUN[: calls[case_id]]],
        )
        for case_id in ("APP-001", "APP-002", "APP-003")
    ]


def test_summary_mean_cost_is_the_average_across_cases():
    assert summarize(_three_cases()).mean_cost_usd == pytest.approx(3 * OPUS_2000_IN_500_OUT)


def test_summary_cost_range_is_the_cheapest_and_dearest_case():
    summary = summarize(_three_cases())

    assert (summary.min_cost_usd, summary.max_cost_usd) == pytest.approx(
        (2 * OPUS_2000_IN_500_OUT, 4 * OPUS_2000_IN_500_OUT)
    )


def test_summary_mean_latency_is_the_average_across_cases():
    assert summarize(_three_cases()).mean_latency_ms == pytest.approx(11_000.0)


def test_summary_latency_range_is_the_fastest_and_slowest_case():
    summary = summarize(_three_cases())

    assert (summary.min_latency_ms, summary.max_latency_ms) == (7_000.0, 14_000.0)


def test_summary_with_an_unknown_case_cost_is_unknown():
    unknown = case_cost(_run(), _retried_risk_scoring("cancelled", []))

    assert summarize([*_three_cases(), unknown]).label == "unknown"


# The LaTeX table included in the report (section 6)


def test_latex_table_has_a_row_per_case():
    table = latex_table(_three_cases(), summarize(_three_cases()))

    assert all(f"{case_id} &" in table for case_id in ("APP-001", "APP-002", "APP-003"))


def test_latex_table_shows_each_cases_cost_in_dollars():
    table = latex_table(_three_cases(), summarize(_three_cases()))

    assert r"\$0.0450" in table


def test_latex_table_labels_each_cost():
    table = latex_table(_three_cases(), summarize(_three_cases()))

    assert "measured" in table


def test_latex_table_marks_an_unreported_call():
    cases = [case_cost(_run(), FALLBACK_RUN)]

    table = latex_table(cases, summarize(cases))

    assert r"risk\_scoring & 1 & claude-opus-5 & unreported & unreported & unreported" in table


def test_latex_table_names_the_dated_pricing_source():
    table = latex_table(_three_cases(), summarize(_three_cases()))

    assert PRICING_SOURCE in table


def test_latex_table_escapes_underscores_in_stage_names():
    table = latex_table(_three_cases(), summarize(_three_cases()))

    assert r"risk\_scoring" in table


# The command: JSONL and result files in, LaTeX table and terminal summary out


def test_cost_report_writes_the_latex_table(tmp_path):
    main(_artifacts(tmp_path))

    assert "APP-002 &" in (tmp_path / "generated" / "cost_table.tex").read_text()


def test_cost_report_prints_each_case_in_the_terminal(tmp_path, capsys):
    main(_artifacts(tmp_path))

    assert "APP-003" in capsys.readouterr().out


def test_cost_report_succeeds_with_exit_status_zero(tmp_path):
    assert main(_artifacts(tmp_path)) == 0


def test_cost_report_case_without_a_result_exits_with_an_error(tmp_path):
    assert main(_artifacts(tmp_path, case_ids=("APP-001", "APP-002"))) == 1
