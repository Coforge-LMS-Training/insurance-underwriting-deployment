"""APP-002 inputs, a graph runner and a service runner shared by the integration tests."""

from pathlib import Path

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from tests.fakes import BilledFailure, NoResponse, ScriptedAdapter
from underwriting.agents.recommendation import PROMPT_VERSION
from underwriting.errors import StructuredOutputError, build_retry_policy
from underwriting.graph import CaseState, Dependencies, build_graph, open_checkpointer
from underwriting.models import ModelAdapter
from underwriting.observability import AttemptRecord, Tracer
from underwriting.policy import Policy, load_policy
from underwriting.records import ExternalRecords
from underwriting.schemas import (
    Claim,
    ClaimClassification,
    ClaimsHistory,
    EnrichmentReasoning,
    IntakeReasoning,
    Memo,
    MemoPoint,
    PropertyRecord,
    ScoringReasoning,
)
from underwriting.service import RunResult, process_application

POLICY = load_policy()
# The real predicate and attempt limit, without the backoff waits.
FAST_RETRY = build_retry_policy(initial_interval=0, jitter=False)
# The DOMAIN.md Section 7 application (APP-002), as submitted.
RAW_APPLICATION = {
    "case_id": "APP-002",
    "submitted_on": "2026-12-01",
    "business_id": "BUS-002",
    "business_name": "Ember & Oak Trattoria",
    "business_class": "full_service_restaurant",
    "locations": 1,
    "annual_revenue": 1200000,
    "years_in_business": 5,
    "alcohol_sales_pct": 22,
    "property_coverage_requested": 250000,
    "liability_coverage_requested": 1000000,
    "solid_fuel_cooking": True,
    "high_volume_cooking": False,
    "fire_suppression_present": True,
    "hood_cleaning_interval_months": 6,
    "prior_claims_last_3_years": 1,
    "business_description": (
        "Full-service Italian restaurant specializing in wood-fired pizzas, "
        "with a beer and wine bar. Kitchen open until 11pm."
    ),
}
DUCT_FIRE = Claim(
    claim_id="CLM-002-01",
    date_of_loss="2025-08-14",
    cause_code="FIRE-OTHER",
    description="Fire started in the exhaust duct serving the wood-burning oven.",
)
RECORDS = ExternalRecords(
    property_records={"BUS-002": PropertyRecord(record_id="PROP-BUS-002", sprinklered=False)},
    claims_history={"BUS-002": ClaimsHistory(record_id="LOSS-BUS-002", claims=[DUCT_FIRE])},
)
NO_CLAIMS_HISTORY = RECORDS.model_copy(update={"claims_history": {}})
INTAKE_OK = IntakeReasoning(
    business_summary="Italian restaurant with a wood-fired oven.", findings=[]
)
ENRICHMENT_OK = EnrichmentReasoning(findings=[])
COOKING_FIRE = ClaimClassification(
    claim_id="CLM-002-01", cooking_fire=True, quote="exhaust duct serving the wood-burning oven"
)
SCORING_OK = ScoringReasoning(
    classifications=[COOKING_FIRE],
    explanation="Solid-fuel cooking, infrequent hood cleaning and a duct fire drive the score.",
)
DUCT_FIRE_POINT = MemoPoint(
    text="CLM-002-01 started in the exhaust duct serving the wood-burning oven.",
    codes=["PRIOR_LOSSES"],
    source_ids=[],
)
MEMO_OK = Memo(
    summary="Wood-fired trattoria whose prior duct fire and hood cleaning drive the score.",
    points=[DUCT_FIRE_POINT],
)
# Breaks the memo contract: the summary may not name a decision; code decides.
MEMO_NAMES_A_DECISION = Memo(
    summary="Refer this trattoria for its prior duct fire.", points=[DUCT_FIRE_POINT]
)
# The model's answers for a run through every agent in the graph, in call order.
FULL_RUN = (INTAKE_OK, ENRICHMENT_OK, SCORING_OK, MEMO_OK)
BAD_OUTPUT = StructuredOutputError("bad output")


def model(
    *outcomes: BaseModel | Exception | BilledFailure | NoResponse, delay_s: float = 0
) -> ScriptedAdapter:
    return ScriptedAdapter("opus", list(outcomes), delay_s=delay_s)


def state(raw_application: dict = RAW_APPLICATION) -> CaseState:
    return {
        "case_id": "APP-002",
        "run_id": "run-1",
        "policy_version": POLICY.policy_version,
        "policy_hash": POLICY.content_hash,
        "raw_application": raw_application,
    }


def config(run_id: str = "run-1") -> RunnableConfig:
    return {"configurable": {"thread_id": f"APP-002:{run_id}"}}


def dependencies(
    scripted: ModelAdapter | None = None,
    *,
    records: ExternalRecords = RECORDS,
    attempts: list[AttemptRecord] | None = None,
    tracer: Tracer | None = None,
    policy: Policy = POLICY,
) -> Dependencies:
    """Dependencies for one run; attempt records go to `attempts` when it is given."""
    sink = attempts if attempts is not None else []
    return Dependencies(
        policy=policy,
        model=scripted or model(*FULL_RUN),
        records=records,
        tracer=tracer or Tracer(write=sink.append),
        recommendation_prompt=PROMPT_VERSION,
    )


async def run(
    scripted: ScriptedAdapter | None = None,
    *,
    raw_application: dict = RAW_APPLICATION,
    records: ExternalRecords = RECORDS,
    attempts: list[AttemptRecord] | None = None,
    node_timeout_s: float = 5,
) -> dict:
    graph = build_graph(retry_policy=FAST_RETRY, node_timeout_s=node_timeout_s)
    return await graph.ainvoke(
        state(raw_application),
        config(),
        context=dependencies(scripted, records=records, attempts=attempts),
    )


async def process(
    tmp_path: Path,
    scripted: ModelAdapter | None = None,
    *,
    raw_application: dict = RAW_APPLICATION,
    run_id: str | None = "run-1",
    records: ExternalRecords = RECORDS,
    attempts: list[AttemptRecord] | None = None,
    tracer: Tracer | None = None,
) -> RunResult:
    """One run of APP-002 through the service, with checkpoints and results under tmp_path."""
    async with open_checkpointer(tmp_path / "checkpoints.sqlite") as checkpointer:
        return await process_application(
            "APP-002",
            raw_application,
            graph=build_graph(retry_policy=FAST_RETRY, node_timeout_s=5, checkpointer=checkpointer),
            deps=dependencies(scripted, records=records, attempts=attempts, tracer=tracer),
            results_dir=tmp_path / "results",
            run_id=run_id,
        )
