# Implementation Plan — Multi-Agent Underwriting Pipeline

**Status:** Implementation for Phases 0–3 is complete, including the four-agent pipeline and live runs. Report evidence for these phases is pending. Phase 4 has a cost report and needs cost-completeness verification and written analysis. Phase 5 failure demonstration and Phase 6 submission remain.
**Companion files:**
- `DOMAIN.md`: the business domain (restaurant BOP underwriting), what each agent does in business terms, the policy explained, and a full worked example. Read it before working on agents, prompts or policy.
- `data/policy_v1.json`: the authoritative underwriting rules.
- `assignment.md`: lab requirements and rubric restored from the supplied lab text, followed by the evidence protocol and LaTeX report tracker.
- `AGENTS.md`: working rules for coding agents.

## 1. Objective and scope

Build an insurance underwriting workflow with four independently testable, LLM-powered agents: intake, enrichment, risk scoring and recommendation. The system keeps case context, produces an auditable recommendation, captures complete execution traces, measures real cost and latency, and recovers or escalates when a dependency fails.

The deliverable is a local, CLI-driven application using shared case state and centralized LangGraph orchestration.

- Entirely synthetic applications, external records and underwriting policy. No real customer data or coverage decisions.
- **Domain:** small commercial insurance, a Business Owner's Policy (BOP) for restaurants (`DOMAIN.md`). The pipeline makes the underwriting decision (approve, deny or refer); it does not calculate a premium. One location per submission, received as a structured JSON application form; no free-text email parsing or document processing. The rules are synthetic, loosely modeled on real practice, and not any carrier's guidelines.
- Four LLM reasoning steps; validation, scoring and policy enforcement are ordinary Python.
- Human review means a persisted, clearly identified referral. No underwriter UI or pause/resume.
- Out of scope: frontend, cross-case memory, cloud deployment. Docker only runs the pipeline (`Dockerfile`, `compose.yaml`); it isn't a deployment. A message queue is optional and only after submission is complete (Section 11).

## 2. Technology decisions

| Layer | Choice | Reason |
|---|---|---|
| Runtime | Python 3.12, uv, committed `uv.lock` | Reproducible environment |
| Orchestration | LangGraph `StateGraph` >=1.2, pinned | Explicit workflow with native retry policies, node timeouts and error handlers |
| State and contracts | `TypedDict` `CaseState` and Pydantic agent I/O models | Explicit state fields and validated agent contracts |
| Graph persistence | `langgraph-checkpoint-sqlite` (`AsyncSqliteSaver`) | Per-case checkpoints of graph state |
| LLM | Claude Opus 5 in Microsoft Foundry, with OpenAI gpt-4o as the fallback model, behind a `ModelAdapter` interface (Section 5, `models/`). One `ChatModelAdapter` serves both providers; each supplies its LangChain chat model and its SDK's error classes. Foundry uses `langchain-anthropic` `ChatAnthropic` given injected `AsyncAnthropicFoundry`/`AnthropicFoundry` clients, `effort` set explicitly; OpenAI uses `langchain-openai` `ChatOpenAI` on the Responses API with `store=False`. Both have `max_retries=0` and a request timeout below the node timeout | Agents see only the adapter, so a provider swap or a fake never touches them; LangGraph owns retries so they don't multiply; Foundry needs its own SDK client class; a fallback on another provider survives a Foundry outage |
| Structured output | `with_structured_output(..., method="json_schema", include_raw=True)` (Claude structured outputs; Claude Opus 5 thinks by default, and a forced tool call, which the default `function_calling` method sends, doesn't work with thinking); record `raw.usage_metadata` first; then accept only `stop_reason` `end_turn` and validate the raw text against the schema (`model_validate_json`), raising `StructuredOutputError` otherwise. LangChain's `parsed` result isn't used: its parser repairs truncated JSON, so a cut-off answer would pass with its missing parts dropped | Typed output plus usage metadata; `include_raw=True` does not raise on parse failure by itself, and an invalid response is still billed |
| Prompts | Versioned files in `src/underwriting/prompts/`; `prompt_version` recorded per attempt | Every output traces back to the prompt that produced it |
| External data | Injected provider functions over JSON fixtures for two required sources, property records and claims history, both looked up by `business_id` (`DOMAIN.md` Section 5) | Swap for real services later without touching agent logic |
| Tracing | Langfuse Cloud `CallbackHandler` (`langfuse.langchain`), OpenTelemetry-based | Visual case-level traces with token usage |
| Structured tracing | `observability.py` writes JSONL attempt and run records to `artifacts/traces.jsonl` | Correlated evidence for cost and latency without an extra dependency |
| CLI | `argparse` + Rich | Run cases, print traces and cost summaries |
| Testing / CI | pytest, pytest-asyncio, Ruff, GitHub Actions | Deterministic offline tests and lint gates |
| Submission report | LaTeX (`report/report.tex`, local only), built locally with `tectonic report/report.tex`; one section per deliverable item; screenshots from `report/screenshots/` for terminal output and Langfuse; code as listings read from the source files | Updated at the end of every phase, so the PDF grows with the work; generated tables come straight from trace data; nothing in `report/` is committed |

Async throughout (`ainvoke`, async agents and nodes): LangGraph node timeouts apply only to async nodes. Model ID, timeouts and max output tokens are configurable. Credentials come from environment variables; never commit secrets or checkpoint files.

## 3. Architecture and state decision

This section is the state/memory design record for rubric item 1. Commit it before any implementation code.

| Category | Decision |
|---|---|
| Architecture | Modular monolith |
| Workflow | Centralized orchestration (LangGraph) |
| Agentic pattern | Prompt chaining |
| Software design pattern | Adapter (injected models and data providers; the model adapter translates provider errors into the pipeline's own) |
| State pattern | Shared case record (`CaseState`, checkpointed) with explicit typed handoffs |
| Resilience pattern | Retry-then-escalate |

```mermaid
flowchart TD
    A[CLI] --> B[process_application]
    B --> I[Intake agent]
    I -->|valid application| E[Enrichment agent]
    I -->|blocking validation issues| H[Escalate / human review]
    E -->|required evidence present| R[Risk scoring agent]
    E -->|required evidence missing| H
    R --> N[Recommendation agent]
    N --> G[Deterministic guardrail]
    G -->|valid: proposed decision| F[Finalize]
    G -->|failed check: forced referral| F
    I -.->|operational failure| H
    E -.->|operational failure| H
    R -.->|operational failure| H
    N -.->|operational failure| H
    H --> F
    F --> Z[Return result]
```

**Routing.** Two kinds of escalation, routed differently:
- **Business escalations** (blocking validation issues, no record in a required source) are conditional edges on case data. Referral triggers found during intake (`RT_APPLICATION_INCONSISTENCY`) and enrichment (`RT_RECORDS_DISCREPANCY`), and uncertainty found during risk scoring, are recorded and the case continues, so recommendation and the guardrail record them and every complete case passes through all four agents. A proposal that fails a guardrail check is not escalated: it becomes a referral that lists each failed check (policy `guardrail`).
- **Operational failures** (timeouts and invalid output after retries) are handled by each LLM node's error handler, which returns `Command(update={"failure": ...}, goto="escalate")`. Errors that shouldn't escalate (authentication, configuration, programming bugs) are re-raised, so they surface as technical failures and are never recorded as underwriting referrals (Section 8).

**State decision: a shared case record with explicit typed handoffs.**

Shared state is selected because the underwriting workflow is sequential, with each stage building on the evidence collected by previous stages, and because an underwriting decision must be explainable from one auditable record per case. LangGraph checkpointing provides a straightforward way to inspect and recover case state.

Shared state has two known risks, and the design addresses both:
- **Coupling:** each stage owns its fields and writes only those (see the CaseState table). No agent reads or modifies another stage's output directly.
- **Over-exposure of data:** agents never receive the whole case record. Thin node wrappers pass each agent only the typed inputs it needs and return its output as a state update. `process_application(...)` is the single entry point.

Message passing was considered. Its advantages are isolation between agents and independent scaling and deployment. They matter when agents are separate services owned by different teams or sit in different security zones, which isn't the case here. The typed handoffs already give each agent the isolation that matters. Message passing would also add messaging infrastructure, delivery guarantees and progress tracking across steps. And because recommendation needs every earlier stage's output, the messages would grow to carry the full case record anyway. Message passing remains the right pattern at the system boundary (submissions in, decisions out; Section 11), not between agents.

**Memory.**
- **Short-term:** the case record. It exists for one case and one run.
- **Long-term:** none, by design. No agent learns from or remembers other cases. Cross-case memory would let information leak between applicants, could give two identical applications different outcomes, and would make decisions impossible to reproduce. The only cross-case knowledge is versioned and reviewable: the policy (`data/policy_v1.json`) and the prompts.
- **Audit history:** checkpoints (the state after each step) and JSONL attempt records (every attempt, including failed ones), kept outside the agents' working state.

### Identity

| Identifier | Example | Purpose |
|---|---|---|
| `case_id` | `APP-001` | Business application identity |
| `run_id` | UUID | One execution |
| `thread_id` | `APP-001:{run_id}` | Checkpoint identity |
| `trace_id` | Langfuse trace ID | Observability identity |

LangGraph loads checkpoints by `thread_id`. A fresh execution always creates a new `run_id` and therefore a new thread, so it never inherits fields such as `failure` or `final_recommendation` from an earlier run. An intentional recovery reuses the previous `thread_id` and invokes the graph with `None` input from **the latest checkpoint that still has pending work** (`aget_state_history`, first snapshot whose `next` is non-empty, then `ainvoke(None, snapshot.config)`): LangGraph's own resume-from-checkpoint, not a custom mechanism. Phase 0 finding on LangGraph 1.2.25: when the error handler re-raises a technical error, LangGraph writes a final checkpoint with nothing pending, so a plain `None` resume on the thread silently does nothing. The smoke test checks both behaviours, so an upgrade that changes either one is caught. Results are saved per run, so repeated executions never overwrite each other.

### CaseState

| Field | Written by | Read by | Purpose |
|---|---|---|---|
| `case_id`, `run_id`, `policy_version` | Entry point | Every node wrapper (trace correlation); entry point (result file) | Identity and policy provenance |
| `raw_application` | Entry point | Intake | Original submission |
| `validated_application`, `validation_issues` | Intake | Enrichment, risk scoring, recommendation (`validated_application`); intake routing edge and escalate (`validation_issues`) | Validated application with business summary and quoted findings; missing/invalid fields |
| `enrichment_data` | Enrichment | Enrichment routing edge, risk scoring, recommendation | Property records and claims history with source IDs and availability; claim-count check; discrepancies |
| `risk_assessment` | Risk scoring | Recommendation, guardrail | Score, verified factors, evidence |
| `proposed_recommendation` | Recommendation | Guardrail | Candidate decision and supporting evidence |
| `final_recommendation`, `status` | Guardrail / escalate | Entry point (result file, CLI) | Terminal outcome |
| `failure`, `escalation_reason` | Error handler / escalate | Escalate; entry point | Failed stage and reason |

Optional fields default to `None`; each stage validates its prerequisites. Attempt records and logs are kept **outside** `CaseState`: LangGraph discards a failed attempt's writes, so anything recorded in state during a failed attempt would disappear.

## 4. Agent contracts

`DOMAIN.md` Section 4 describes these responsibilities in business terms; Section 7 walks one application through all of them.

| Agent | Input | LLM reasoning | Deterministic checks | Output |
|---|---|---|---|---|
| Intake | Application JSON | Report findings in `business_description`, only in the closed intake categories (policy `finding_categories.intake`: a cooking type or alcohol answer the text contradicts, or an exposure the fields don't capture, such as a DJ with dancing, catering or delivery vehicles), each with a verbatim quote; write a short business summary | Schema validation; every field in policy `application_required_fields` present and valid (a missing or invalid field is a blocking issue); verify each finding's category, fields, quote and precondition; a verified finding raises `RT_APPLICATION_INCONSISTENCY` | `ValidatedApplication` with summary and findings, issues |
| Enrichment | Validated `Application` | Quote the named claim when equipment or suppression at the time of loss differs from the current declaration | Look up both records by `business_id`, record source availability, and verify findings. A verified historical difference or more claims in the lookback than declared raises `RT_RECORDS_DISCREPANCY` | `EnrichmentData` with records and discrepancies |
| Risk scoring | Application + enrichment + policy | Classify each `FIRE-OTHER` claim, or claim with no cause code, as cooking-related or not, quoting the claim description; explain the result | Knockouts; all six risk factors; quote verification; score range; `requires_referral` | `RiskAssessment` |
| Recommendation | Application + enrichment + assessment + policy | Write the underwriter memo | Decision precedence; reason codes; policy-defined information requests | `ProposedRecommendation` |

**Risk-scoring rules.** The LLM never decides which rules are evaluated.
- Code evaluates **every** rule in the policy against the structured evidence.
- Where a rule input exists only in unstructured text (for example, whether a claim with the generic cause code `FIRE-OTHER` was cooking-related), code asks the LLM for that specific fact, and the answer must quote the claim description. A fact the LLM can't establish, or whose citation fails verification, is recorded as **unknown**. It is never dropped and never treated as zero.
- **Score range:** code computes `score_min` and `score_max`. Verified rules contribute their points to both. An unknown input contributes its lowest possible points to `score_min` and its highest to `score_max`: an unclassified `FIRE-OTHER` claim counts 10 (other claim) in `score_min` and 20 (cooking fire) in `score_max`. If the two ends fall in different decision bands, the unknown could change the outcome, so `requires_referral` is set. Example with bands 0–30 approve, 31–60 refer, 61–100 deny: verified 15 plus one unclassified claim gives 25–35, which crosses bands, so the case is referred. Verified 55 plus the same claim gives 65–75, which is deny either way.
- The score is calculated by code from rule results and policy weights only. The LLM explains the result and flags ambiguities.

**Decision precedence** (code, in the recommendation agent):
1. Any knockout → deny.
2. `score_min` in the deny band → deny. Unknowns and discrepancies can only make a risk look worse, so they can't rescue it.
3. Any referral trigger, or `requires_referral` → refer.
4. Otherwise the band of the score decides.

Code selects reason codes from fired rules, knockouts and referral triggers. For a referral with a range spanning bands, code also selects the applicable entries in `uncertainty_reasons` and identifies the property record or claim IDs. Memo validation requires that every citation belongs to this case and that the memo covers each recorded uncertainty reason. Code selects the matching `information_requests` and fills the claim ID from the record. Claim classification reads `cooking_fire_cause_code` and `cause_codes_requiring_classification` from the prior-loss rule.

`guardrail` and `escalate` are code, not LLM agents. A risk-based referral (a normal business outcome) is recorded separately from an operational escalation (`ESC_STAGE_FAILURE`). Missing data stays explicitly unknown; it is never treated as zero claims or as a rule that passed. Enrichment uses deterministic lookups, not an LLM tool loop.

### Domain decisions (resolved)

Drafted and documented in `DOMAIN.md` and `data/`:
- Application: a structured JSON form whose fields are all required (policy `application_required_fields`); `business_description` is the only free text. Two record sources (property records, claims history), both keyed by `business_id`.
- Policy v1: 3 knockouts, 2 referral triggers, 6 risk factors, decision bands (0–30 approve, 31–60 refer, 61–100 deny), unknown handling and decision precedence.
- Test cases, all checked by hand against the policy:

| Case | Business | Expected |
|---|---|---|
| APP-001 | Harbor Street Café | Score 0, **approve** |
| APP-002 | Ember & Oak Trattoria | Score 55, **refer** |
| APP-003 | Night Owl Grill & Tap | Score 75, **deny** |
| APP-004 | Golden Lantern Kitchen | Blocking intake issues, **escalated after intake** |
| Fault injection | APP-002, risk scoring call | Transient: recovers to refer. Persistent: retries, then escalates |

The 3-year claims lookback is measured from `submitted_on`. Knockouts and referral triggers are tested with inline inputs, not fixtures.

### Resolved in Phase 0 (2026-12-02)

- **Endpoint:** Claude in Microsoft Foundry, API-key authentication (`ANTHROPIC_FOUNDRY_API_KEY` plus `ANTHROPIC_FOUNDRY_RESOURCE` or `ANTHROPIC_FOUNDRY_BASE_URL`). The `model` parameter is the Foundry deployment name (`UNDERWRITING_MODEL`, default `claude-opus-5`, the deployment on the project's Foundry resource).
- **Model:** Claude Opus 5. Thinking is on by default and left on; `effort` is set explicitly (`medium`, configurable). No `temperature`/`top_p`/`top_k` (rejected) and no forced tool choice (incompatible with thinking).
- **Fallback model:** OpenAI gpt-4o (`OPENAI_API_KEY`; `UNDERWRITING_FALLBACK_MODEL`, default `gpt-4o`), always on. A different provider, so the fallback still answers when Foundry itself is down. `FallbackAdapter` calls it only when the primary is unavailable (`ModelUnavailableError`: timeout, connection error, 429, 5xx). Invalid output is retried on the primary, and rejected requests (`ModelRequestError`: bad key, unknown deployment, invalid request) are never retried or sent to the fallback, so a misconfiguration isn't hidden. Usage names the model that answered, so each call is priced at its own rate. OpenAI's deprecations page lists gpt-4o's API shutdown for 14 Jan 2027; set `UNDERWRITING_FALLBACK_MODEL` and its price before then.
- **Pricing (dated source):** Opus 5 $5 input / $25 output per million tokens. Foundry bills Anthropic's standard per-model rates through the Azure Marketplace in Claude Consumption Units ($0.01 each); US Data Zone deployments cost 1.1x. Source: [platform.claude.com pricing, "Claude in Microsoft Foundry pricing"](https://platform.claude.com/docs/en/about-claude/pricing#claude-in-microsoft-foundry-pricing), checked 2026-12-02. gpt-4o $2.50 input / $1.25 cached input / $10 output per million tokens; OpenAI caches long prompts automatically, so the fallback's cached input tokens are priced at the cached rate. Source: [openai.com API pricing](https://openai.com/api/pricing/), checked 2026-12-04.
- **Timeouts:** 45-second request timeout on the SDK client, 100-second node run timeout (a timed-out primary request plus the fallback request must fit inside it: 2 × 45 < 100, enforced in `config.py`), 16,000 max output tokens; all configurable.
- **Refusals:** server-side `fallbacks` isn't available on Foundry. A `refusal` stop reason produces no parsed output, so it raises `StructuredOutputError`: retried, then escalated as an operational failure.

## 5. Repository layout

```text
underwriting-pipeline/
├── PLAN.md
├── DOMAIN.md                  # business domain, agent responsibilities, worked example
├── assignment.md              # lab requirements, rubric, PDF evidence tracker
├── AGENTS.md                  # coding-agent working rules
├── CLAUDE.md                  # imports AGENTS.md
├── README.md                  # written in Phase 6
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile                 # the pipeline image
├── compose.yaml               # app: the pipeline, with .env passed at run time
├── .github/workflows/ci.yml
├── src/underwriting/
│   ├── config.py
│   ├── schemas.py
│   ├── agents/
│   │   ├── intake.py
│   │   ├── enrichment.py
│   │   ├── risk_scoring.py
│   │   └── recommendation.py
│   ├── prompts/
│   ├── records.py             # external property and claims records
│   ├── models/                # model adapters; agents see only ModelAdapter, Prompt, ModelUsage
│   │   ├── base.py            # the ModelAdapter interface and its types
│   │   ├── chat.py            # ChatModelAdapter: one structured call, provider errors translated
│   │   ├── foundry.py         # the primary: Claude in Foundry
│   │   ├── openai.py          # the fallback: OpenAI gpt-4o
│   │   ├── fallback.py        # primary, then fallback when the primary is unavailable
│   │   ├── faults.py          # fault injection for the failure demonstration
│   │   └── factory.py         # build_model_adapter: primary, fallback and any fault
│   ├── policy.py              # loads and validates policy_v1.json
│   ├── errors.py              # error types and retry predicate
│   ├── graph.py
│   ├── service.py
│   ├── observability.py
│   └── cli.py
├── data/
│   ├── applications.json      # APP-001..004 under `cases`, keyed by case_id, with expected outcomes
│   ├── external_records.json  # property_records and claims_history, each keyed by business_id
│   └── policy_v1.json         # authoritative underwriting rules
├── scripts/
│   ├── smoke_langgraph.py
│   └── cost_report.py         # JSONL → report/generated/cost_table.tex
├── tests/
│   ├── unit/
│   └── integration/
├── report/                    # gitignored, local only: nothing in it is committed
│   ├── screenshots/           # the user's screenshots, named <section>-<what>.png (e.g. 02-intake-tests.png)
│   ├── report.tex             # one file: title page and one section per deliverable item; images from screenshots/
│   ├── generated/             # tables written by scripts (cost_table.tex)
│   └── report.pdf             # the submission
└── artifacts/                 # gitignored
    ├── traces.jsonl
    ├── checkpoints.sqlite
    └── results/               # {case_id}/{run_id}.json
```

Inputs are JSON fixtures committed to git; SQLite holds only LangGraph checkpoints. Unit tests use small inline inputs, not `data/`, so editing a fixture never breaks unrelated tests.

## 6. Implementation phases

Phases follow the lab's Parts 1–6 and its suggested build order: the state design is decided and committed before any orchestration code; each agent is built and tested on its own; two agents are connected before the rest; tracing starts with the first connection; failure handling comes last. Phase N implements Part N. Phase 0 is setup.

**The report is built as we go.** At the end of every phase, the agent lists the screenshots needed and their file names; the user takes them and saves them in `report/screenshots/`; the agent then updates that phase's section of `report/report.tex` and rebuilds `report/report.pdf`, so the PDF is always a correct partial submission. Everything in `report/` stays local and is never committed. A phase is not done until its report section renders with its real screenshots and code listings. The detailed steps are in the evidence protocol in `assignment.md`.

Work test-first: write the failing test, make the smallest change that passes, run tests and Ruff.

| Phase | Lab part | Deliverable item (report section) | Rubric points |
|---|---|---|---:|
| 0 | Setup | Report skeleton | — |
| 1 | Part 1: state and memory design | 1 | 8 |
| 2 | Part 2: standalone agents | 2 | 15 |
| 3 | Part 3: pipeline with tracing | 3, 4, 5 | 15 + 15 + 8 |
| 4 | Part 4: cost and latency | 6 | 12 |
| 5 | Part 5: failure handling | 7 | 17 |
| 6 | Part 6: CI pipeline | 8 | 10 |

### Phase 0 — Setup

- [x] Review `DOMAIN.md` and the `data/` fixtures; resolve the open decision in Section 4. *(`data/applications.json` and `data/external_records.json` written; each expected outcome re-derived from `policy_v1.json` by an independent script.)*
- [x] **First commit:** `PLAN.md`, `DOMAIN.md` and `data/`, before any implementation code. This commit is the evidence that the design came first (rubric item 1).
- [x] Initialize the uv project, lock file, Ruff, pytest, `.env.example` and `.gitignore` (`report/`, `artifacts/`).
- [x] CI workflow (`ruff check`, `ruff format --check`, `pytest -m "not llm"`), running on every push from now on. Part 6 is only *captured* last; CI runs throughout.
- [x] Report skeleton (local only): `report/report.tex` with one section per deliverable item, reading images from `report/screenshots/`. A missing screenshot renders as a labeled placeholder, so the report builds from day one: `tectonic report/report.tex`.
- [x] Containers: `Dockerfile` (the pipeline: Python 3.12, locked dependencies, non-root; secrets passed from `.env` at run time, never baked in) and `compose.yaml` (`app`).
- [x] Write `scripts/smoke_langgraph.py` and verify on the installed versions (2026-12-02: 16 of 16 checks pass, live calls and Langfuse included, inside the container):
  - the custom retry predicate retries `InjectedTimeout` and `StructuredOutputError` but not a plain `ValueError`;
  - after retries run out, an error handler returning `Command(goto="escalate")` routes to `escalate`, and the failed node's normal successor never runs;
  - an error the handler re-raises propagates out of `ainvoke` as a technical failure;
  - a second run of the same `case_id` on a new thread starts from clean state;
  - after a run stops on a re-raised technical error, resuming the same thread from the latest checkpoint with pending work re-runs the failed node and does not re-run completed stages (a plain `None` resume is a no-op on LangGraph 1.2.25);
  - a node run timeout raises `NodeTimeoutError`, and a `finally` block still writes the attempt record after cancellation;
  - `runtime.execution_info.node_attempt` increments across retries;
  - a bad structured response yields `parsing_error`, its usage is recorded, and the adapter then raises `StructuredOutputError`;
  - cache creation and cache read token counts in `usage_metadata` are zero;
  - which exception classes `langchain-anthropic` raises for timeout, connection, rate-limit, 5xx and authentication errors, and that the adapter translates them into `ModelUnavailableError` or `ModelRequestError`;
  - an unavailable primary deployment falls back to the OpenAI fallback model, and usage names the model that answered;
  - `AsyncSqliteSaver` readback and the Langfuse callback, with one small live call through the adapter, and one direct call to the fallback model.

**Exit gate:** design committed first, smoke checks pass, CI green, the skeleton report builds.

### Phase 1 — Part 1: State and memory design

The lab asks for two things: the choice (shared state or message passing) with its reasoning, and what data each agent reads and produces.

- [x] Confirm `PLAN.md` Section 3 (state decision, alternative considered, memory) and Section 4 (agent contracts) are final, and that the CaseState table shows which stage writes and reads each field.
- [x] Any change after the first commit is a separate, clearly described commit, so the history still shows the design preceded the code.

**Report, section 1:** written in the report itself, not screenshotted: the state decision and its comparison with message passing, memory, the agent contracts and the CaseState read/write table as LaTeX tables, and a generated `git log` excerpt showing the design commit before the first code commit.

**What earns the points (8):** an explicit choice; reasoning that compares it with the alternative; per-agent reads and writes; visible proof it came before implementation.

### Phase 2 — Part 2: Standalone agents

The lab names the functions: `intake_agent`, `enrichment_agent`, `risk_scoring_agent` and `recommendation_agent`. Each makes an LLM call for its reasoning step and is tested with a hardcoded, known input before anything is connected.

- [x] Pydantic contracts, data providers, policy loader. (Error types, the model adapter factory and its fakes exist since Phase 0.)
- [x] `intake_agent`: required-field and type checks (APP-004: missing fields are blocking issues); description consistency check with quote verification (APP-002: no findings, plus a business summary); an uncaptured exposure raises `RT_APPLICATION_INCONSISTENCY`; invalid output.
- [x] `enrichment_agent`: property and claims lookups by `business_id`, source availability, claim count and verified historical differences. The enrichment prompt asks for evidence about conditions at the time of loss.
- [x] `risk_scoring_agent`: knockouts, all six risk factors, `FIRE-OTHER` classification with quote verification, unclassified claim gives a 10/20 score range, boundary values.
- [x] `recommendation_agent`: decision precedence, reason codes, information requests and memo. Cover a 30–35 referral with missing sprinkler status and a 65–75 denial with an unresolved loss.
- [x] One test file per agent (`tests/unit/test_intake_agent.py` and so on), each with a hardcoded input and the expected business result from `DOMAIN.md` Section 7. Fake model responses in CI; one live-model run per agent (marked `llm`), since fakes don't show the LLM reasons well.
- [x] Screenshot each agent's passing test output into `report/screenshots/`.

**Exit gate:** four agents callable and tested without LangGraph, Langfuse or network in unit tests.

**Report, section 2:** for each agent, the test code and its passing terminal output (`uv run pytest tests/unit/test_<agent>.py -v`); then the live-model run for all four.

**What earns the points (15):** all four functions exist with the lab's names, each makes an LLM call, each has its own test with a known input, and the passing output is visible.

### Phase 3 — Part 3: Connect the pipeline with tracing

Follow the lab's order: connect two agents, add tracing, confirm a clear trace, then add the remaining agents one at a time.

- [x] `StateGraph(CaseState)` with the intake and enrichment nodes, the intake business-routing edge and the shared error handler; confirm enrichment receives what it needs.
- [x] Async SQLite checkpointing with `thread_id = {case_id}:{run_id}`; test readback.
- [x] Tracing for every agent: what it received, what it produced, duration and token usage. JSONL attempt records written in `finally`, outside graph state; Langfuse callback plus an explicit observation per agent with its business input and output; flush before the CLI exits.
- [x] Confirm the two-agent trace is clear before adding more.
- [x] Add `risk_scoring_agent`; confirm the handoff and its trace. Then `recommendation_agent`; confirm again (2026-12-03: APP-001 to APP-003 live through all four agents give approve 0, refer 55, deny 75, one Langfuse trace each).
- [x] Business routing: blocking intake issues and missing required evidence go to `escalate`; referral triggers and `requires_referral` continue through recommendation and the guardrail.
- [x] Guardrail with normal business-referral behavior: a failed check forces a referral that lists what failed, never an escalation (2026-12-03: APP-001 to APP-003 live end with approve, refer, deny and no findings; APP-004 escalates after intake).
- [x] `process_application(...)` and CLI: run a case by ID with a new `run_id`, write the result JSON, and print a readable trace: one panel per agent with received, produced, duration and tokens. Panels are compact by default (one line per field); `--full` prints the complete JSON.
- [x] Happy-path, missing-prerequisite, guardrail, case isolation and checkpoint recovery tests (Section 9).
- [x] Keep eight runnable examples: APP-001 to APP-004, APP-007, APP-011, APP-012 and APP-014. Verify the additional cases and test-only regressions through the service and graph with an injected fake model; capture `02-scenario-tests.png` for the report. Live interpretation remains to be evaluated.
- [x] Run APP-001 to APP-003 against the live model and check against expectations (0 approve, 55 refer, 75 deny); run APP-004 and confirm it escalates after intake. Screenshot each CLI trace into `report/screenshots/`. (2026-12-03: `uv run underwriting run APP-001 APP-002 APP-003 APP-004` gives approve 0, refer 55, deny 75 and `ESC_INCOMPLETE_APPLICATION`; screenshots pending.)

**Exit gate:** four-stage workflow works end to end on all three cases, with complete traces.

**Report:**
- **Section 3 (pipeline code):** `CaseState`, `graph.py` (nodes, edges, routing, error handler), one node wrapper showing the typed handoff, `service.py`.
- **Section 4 (tracing implementation):** the tracing code in `observability.py` and the node wrapper that calls it, one JSONL attempt record, one Langfuse trace view.
- **Section 5 (full traces):** for each of APP-001, APP-002 and APP-003, the CLI trace showing all four agents, plus its Langfuse trace.

**What earns the points (15 + 15 + 8):** all four agents connected through the shared case record; every step's trace shows agent, input, output, duration and tokens; three complete, legible traces. Keep screenshots readable: one case per page if needed.

### Phase 4 — Part 4: Cost and latency budgeting

- [x] `scripts/cost_report.py` reads the JSONL records and writes `report/generated/cost_table.tex` (included in section 6) and a terminal summary. Numbers go straight from traces into the report, never typed by hand.
- [x] Per case: model, dated pricing source, reported tokens, cost labeled measured or unknown, and end-to-end latency; plus mean and range across the three cases.
- [x] Cross-check against Langfuse and explain any difference.
- [x] Record every provider call's deployment, outcome and nullable usage, including a failed primary followed by a successful fallback. A run with unreported usage is labeled unknown and its known cost is a lower bound; cover this case in the cost-report tests.
- [x] Read the cost and latency fields from historical result files regardless of memo schema version; test old and current results without changing the model output contract.
- [x] Restore `assignment.md` from the supplied lab text and recreate the evidence tracker.
- [x] Refresh the measured runs and cost table for the submitted implementation; done with runs `1fcb2e25`, `ada8c0b0` and `b1e8ea9c`.
- [x] Write the analysis in section 6: compare the measured numbers with stated assumed budgets for a real-time and an overnight batch use case, name the bottleneck, give a specific conclusion, and note that three samples don't establish production percentiles.

**Exit gate:** reproducible numbers and a justified conclusion.

**Report, section 6:** the generated cost and latency table, the terminal output of `cost_report.py`, and the written analysis.

**What earns the points (12):** actual numbers from the captured traces, cost and latency per case, and a specific real-time vs batch conclusion with reasons.

### Phase 5 — Part 5: Simulate and handle a failure

- [x] Retry policies with the explicit predicate, node run timeouts and error handlers on every LLM node (Section 8).
- [x] Fault injection in the model factory, wrapping the whole adapter (primary and fallback) so the fallback can't rescue an injected fault, scoped to APP-002's risk scoring call, set by environment variable: transient mode (fails N times, then succeeds) and persistent mode. Raise `InjectedTimeout`, not the built-in `TimeoutError`.
- [x] Failed attempts recorded in JSONL; unavailable usage recorded as unknown, not zero.
- [x] Non-retryable failures (authentication, configuration, programming errors) are not retried, are re-raised by the handler, and are recorded by the service as technical failures, not referrals; tested.
- [x] Must-have failure tests (Section 9).
- [x] CLI runs of both modes, screenshotted into `report/screenshots/`: visible attempts with timing, escalation reason, final human-review status, no crash, and no recommendation produced in persistent mode.
- [x] Rerun the three normal cases; if behavior changed, refresh the cost report and mark affected report sections `stale`.

**Exit gate:** normal workflow still correct; the failure demo retries then escalates; tests prove no recommendation runs after a failed risk assessment.

**Report, section 7:** the fault injection code; the retry policy and error handler code; the transient run (recovers to refer); the persistent run (retries, then escalates for human review); the failure tests passing.

**What earns the points (17):** the failure is deliberate and on a specific case; retries are visible; then escalation; the process doesn't crash; no incomplete or wrong recommendation is produced.

### Phase 6 — Part 6: CI pipeline and submission

- [x] CI runs `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest -m "not llm"` over all agent code, tests and tracing. Fakes and temporary SQLite only; the Langfuse callback is not attached when keys are absent.
- [x] README: setup, configuration, CLI usage, architecture summary, fault modes, limitations, production path.
- [ ] Push the final commit and confirm CI is green on it.
- [ ] Verify every report section against the submitted commit: for each item, `git diff <recorded sha>..HEAD -- <item files>`; recapture any item whose files changed.
- [ ] Final read of `report/report.pdf`: items in the required order, every screenshot legible, no placeholders, no secrets.

**Exit gate:** CI green on the submitted commit and `report/report.pdf` complete.

**Report, section 8:** the passing GitHub Actions run on the submitted commit, with the job steps visible.

**What earns the points (10):** code, tests and tracing pushed, and a passing pipeline run.

## 7. Observability contract

One JSONL record per agent attempt, plus a run-level summary. Monotonic clocks for durations, UTC timestamps for correlation. JSONL is authoritative for cost and latency; Langfuse is the visual trace and a cross-check.

| Field | Purpose |
|---|---|
| `case_id`, `run_id`, `thread_id`, `trace_id`, `stage`, `attempt` | Correlation; `attempt` from `runtime.execution_info.node_attempt` |
| `started_at`, `ended_at`, `duration_ms`, `status` | Timing and outcome: `success`, `error` or `cancelled` |
| `input`, `output` | Business data in and out; null output on failure |
| `prompt_version`, `usage` | The prompt used, and one `ModelUsage` (model, outcome, input and output tokens, cache counts) per model call. A call that reported no usage (no response, an error response, or a response without usage) has null token counts. An empty list means the stage made no call, or its call was cancelled before it ended. |
| `error_type`, `error_message`, `retryable` | Failure diagnosis |
| (cost) | Not stored per record: `cost_report.py` prices each `usage` entry by its model. Labelled `measured` when every call reported tokens and `unknown` when any call did not; an unknown cost is the known lower bound. |

**Cost completeness:** a primary call that failed before the fallback answered stays in the attempt's `usage` with null token counts, so the run's cost is `unknown`, never measured from the fallback alone.

**Langfuse.** One trace per run: `Tracer.trace_run` opens a root observation named after the case, each agent attempt is an `agent` observation with its business input and output, and Langfuse's LangChain handler, attached to the chat model in the model factory, adds the model call as a `generation` with its tokens underneath. Attaching the handler to the model, not to the graph's run config, keeps LangGraph's and LangChain's internal steps out of the trace; `should_export_span=is_langfuse_span` drops the Anthropic SDK's duplicate OpenTelemetry span.

Write each record in a `finally` block: a node timeout cancels the coroutine with `asyncio.CancelledError`, which `except Exception` does not catch. Reaching the `finally` block isn't enough; the status must be classified explicitly. Catch `asyncio.CancelledError` separately, set `status="cancelled"`, and re-raise it. LangGraph then raises `NodeTimeoutError`, which the error handler records as the failure type. Unreported usage is unknown, not zero.

```text
call_cost_usd   = ((input_tokens − cache_read_tokens) × input_price
                   + cache_read_tokens × cached_input_price
                   + output_tokens × output_price) / 1,000,000
case_cost_usd   = sum of call costs, including retries
case_latency_ms = monotonic end − monotonic start (measured directly, not summed from spans)
                  + for a resumed run, each earlier invocation's first-to-last checkpoint time
                    (the waits between invocations are not counted)
```

**Prompt caching is not enabled for Claude** (no `cache_control` in prompts), so Claude calls report no cache tokens and have no cached price. OpenAI caches long prompts automatically, so the gpt-4o fallback can report cache reads, priced at its cached input rate. Every call records the cache creation and cache read counts from `usage_metadata.input_token_details`; the cost report rejects cache creation tokens, and cache reads for a model without a cached price, rather than pricing them wrongly.

Usage from failed calls counts: a response that fails structured-output parsing is still billed, so its usage is recorded before the error is raised. A call with no usage (timed out, an error response, or a response that reported none) is recorded with null token counts, and the case's cost is `unknown`.

The report shows per-case cost and latency, mean, range and the main bottleneck, compares them to stated assumed budgets, and names the changes that would alter the conclusion (for example, parallel enrichment lookups or a smaller model for intake).

## 8. Failure policy

Starting configuration: 3 attempts total, 1-second initial interval, exponential backoff with jitter, 100-second node run timeout, 45-second request timeout on the SDK client. Within one attempt, an unavailable primary falls back to the fallback model (Section 4); only when both fail does the attempt fail and LangGraph retry.

| Failure | Handling |
|---|---|
| Timeout, connection error, rate limit, 5xx | Bounded retry, then escalate |
| Invalid structured output | `StructuredOutputError`; bounded retry, then escalate |
| Missing or contradictory evidence | Business outcome, no retry, no invented values: a missing record escalates (`ESC_MISSING_RECORDS`); a contradiction raises a referral trigger (`RT_RECORDS_DISCREPANCY`) |
| Authentication or configuration error | No retry; handler re-raises; service records a technical failure |
| Programming or persistence error | No retry; handler re-raises; never reported as a decision or a saved referral |

**Retry predicate.** LangGraph's default `retry_on` doesn't retry `ValueError` or `OSError` subclasses, which include Pydantic's `ValidationError` and the built-in `TimeoutError`. `errors.py` defines `RetryableStageError` with subclasses `InjectedTimeout`, `StructuredOutputError` and `ModelUnavailableError`, and an explicit predicate that retries those and `NodeTimeoutError`. Model adapters translate provider exceptions (classes confirmed in Phase 0) into these types, so the predicate doesn't import any provider SDK; `ModelRequestError` is never retried.

**Error handler.** Each LLM node shares one handler:

```python
def handle_stage_error(state: CaseState, error: NodeError) -> Command:
    if not is_retryable(error.error):
        raise error.error  # auth, config, bugs: technical failure, not a referral
    return Command(update={"failure": build_failure_record(error)}, goto="escalate")
```

An integration test asserts that `recommendation` never runs after a failed risk assessment, and that a re-raised error is recorded as a technical failure.

**Persistence.** After `ainvoke` returns, the service writes `artifacts/results/{case_id}/{run_id}.json` atomically (temporary file, then rename). If checkpoint or result persistence fails, the run fails visibly; it never reports success.

## 9. Testing

| Level | Must-have | Stretch |
|---|---|---|
| Unit | Four agents against business expectations; structured-output error raising; every policy rule evaluated; each knockout and referral trigger (inline inputs); decision precedence, including `score_min` in the deny band overriding a referral trigger; a score range crossing decision bands sets `requires_referral` and a range within one band doesn't; failed-parse usage recorded; score boundaries; guardrail; cost calculation | Provider edge cases |
| Graph integration | Intake→enrichment handoff; full workflow; missing prerequisite routes to `escalate`; transient failure recovers; persistent failure escalates and `recommendation` doesn't run; invalid output retries then escalates; non-retryable error surfaces as technical failure; guardrail forces referral; **case isolation** (two runs of one `case_id` get separate threads and results, and the second inherits nothing); **checkpoint recovery** (a run stopped by a re-raised error resumes on the same thread, from the latest checkpoint with pending work, without re-running completed stages) | Real node timeout |
| Observability | Required trace fields present; failed attempts recorded | Usage completeness; no token double-counting |
| Live model | Three cases with expected outcomes | Additional edge cases |

CI runs the offline, deterministic tests on every push and pull request. Live-model tests are marked `llm`; CI runs them only after a merge to main (the `live-evals` job, with the Foundry key and resource as repository secrets), and they can also be run manually.

## 10. Definition of done

- Four agents independently tested, with fakes and against the live model.
- APP-001 to APP-003 produce the expected outcomes (approve, refer, deny) with complete traces; APP-004 escalates after intake.
- Cost and latency come from measured calls.
- Transient failure recovers; persistent failure retries, then escalates with no unsupported recommendation; non-retryable errors surface as technical failures.
- Case isolation and checkpoint recovery are demonstrated by tests.
- CI green on the submitted commit; every evidence item in `assignment.md` is `captured`; `report/report.pdf` built with no placeholders.

## 11. Production path (README only, not built)

- **Load leveling:** a queue in front of `process_application(...)` absorbs spikes; graph and agents don't change. Acknowledge messages only after the result is saved, and don't stack broker retries on graph retries. *Optional build:* a minimal RabbitMQ version, only after the Phase 6 exit gate is met.
- **Durable orchestration:** for long human-review waits and multiple workers, a durable workflow engine (Temporal or the client's cloud-native equivalent).
- **Storage:** PostgreSQL for concurrent workers; object storage for documents.
- **Operations:** per-stage latency and backlog metrics, SLA alerts, underwriter override rate as a quality signal, circuit breakers on data sources.
- **Governance:** prompts, policies and models promoted through an evaluation gate; restricted audit storage for full prompts and responses.

## References

- [LangGraph fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance): retry policies, default `retry_on`, async node timeouts, error handlers, `execution_info` (v1.2+).
- [LangGraph nodes](https://docs.langchain.com/oss/python/langgraph/graph-api-nodes): `add_node(retry_policy=..., timeout=..., error_handler=...)`.
- [AsyncSqliteSaver](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/aio/AsyncSqliteSaver).
- [ChatAnthropic structured output](https://reference.langchain.com/python/langchain-anthropic/chat_models/ChatAnthropic/with_structured_output).
- [ChatOpenAI](https://reference.langchain.com/python/langchain-openai/chat_models/ChatOpenAI) and [OpenAI model deprecations](https://platform.openai.com/docs/deprecations).
- [Langfuse LangGraph integration](https://langfuse.com/integrations/frameworks/langgraph).
- [Langfuse token and cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking).
- [Anthropic — Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) (assigned reading).
