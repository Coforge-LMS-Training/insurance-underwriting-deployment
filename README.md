# insurance-underwriting-multi-agent

A multi-agent underwriting pipeline for a synthetic restaurant Business Owner's Policy (BOP)
program. Four LLM-powered agents (intake, enrichment, risk scoring and recommendation) take a
structured application to an auditable decision: approve, refer or deny. Applications they can't
decide are escalated for human review. Every agent attempt is traced, every model call is costed,
and a failing model call is retried, then escalated, never guessed.

All applications, external records and underwriting rules are synthetic. The pipeline makes no
real coverage decisions and calculates no premium.

| Document | What it holds |
|---|---|
| [`DOMAIN.md`](DOMAIN.md) | The business domain, what each agent does in business terms, and one application walked through every agent |
| [`PLAN.md`](PLAN.md) | Design decisions: architecture, state, agent contracts, observability and failure policy |
| [`data/policy_v1.json`](data/policy_v1.json) | The authoritative underwriting rules: risk factors, points, decision bands, knockouts and referral triggers |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
cp .env.example .env    # then fill in the keys below
```

The offline tests and smoke checks need no credentials. Running cases needs a Claude deployment
in Microsoft Foundry, and AWS credentials that may call the fallback model on Amazon Bedrock
(`aws sso login`, with `AWS_PROFILE` set).

## Configuration

Settings are read from environment variables; the command line loads `.env` first. Keys are held
as secrets and never printed.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_FOUNDRY_API_KEY` | (required) | Key for the Foundry resource |
| `ANTHROPIC_FOUNDRY_RESOURCE` | | Foundry resource name, e.g. `my-resource`; set this or the base URL, not both |
| `ANTHROPIC_FOUNDRY_BASE_URL` | | Full Foundry endpoint, in place of the resource name |
| `UNDERWRITING_MODEL` | `claude-opus-5` | The primary model's Foundry deployment name |
| `UNDERWRITING_USE_FALLBACK` | `true` | `false` builds Claude alone, with no fallback or its credentials |
| `UNDERWRITING_FALLBACK_PROVIDER` | `bedrock` | Who answers when the primary is unavailable: `bedrock` or `openai` |
| `BEDROCK_MODEL` | `us.openai.gpt-6.2-sol` | The GPT model on Amazon Bedrock, named by its inference profile |
| `AWS_REGION` | `us-east-1` | The Bedrock region. Credentials come from the standard AWS chain: the task role on ECS, a profile or login locally |
| `OPENAI_API_KEY` | (required with the `openai` fallback) | Key for the OpenAI API |
| `UNDERWRITING_FALLBACK_MODEL` | `gpt-4o` | The OpenAI model, with the `openai` fallback |
| `UNDERWRITING_PROVIDER` | `foundry` | `ollama` runs every call on a local Ollama model, with no fallback and no cloud keys |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | The Ollama server |
| `OLLAMA_MODEL` | `gemma3:12b` | The local model, when the provider is `ollama` |
| `UNDERWRITING_EFFORT` | `medium` | Claude's effort level: `low`, `medium`, `high`, `xhigh` or `max` |
| `UNDERWRITING_MAX_OUTPUT_TOKENS` | `16000` | Output token cap per call |
| `UNDERWRITING_REQUEST_TIMEOUT_S` | `45` | Timeout for one model request |
| `UNDERWRITING_NODE_TIMEOUT_S` | `100` | Timeout for one agent attempt; must exceed two request timeouts, so the fallback has time to answer |
| `UNDERWRITING_FAULT_MODE` | (unset) | `transient` or `persistent`; see [Fault injection](#fault-injection) |
| `UNDERWRITING_FAULT_FAILURES` | `2` | How many calls a transient fault fails: 1 or 2, so one of the 3 attempts succeeds |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | (unset) | Send traces to Langfuse; without them, runs are traced to JSONL only |
| `LANGFUSE_BASE_URL` | Langfuse Cloud | The Langfuse host, when not the default |

## Usage

```bash
uv run underwriting run APP-001 APP-002 APP-003 APP-004   # run cases, each with a new run_id
uv run underwriting run APP-007 APP-011 APP-012 APP-014 --full
uv run underwriting run APP-002 --full                    # print each agent's input and output in full
uv run underwriting resume APP-002 <run_id>               # finish a run stopped by a technical failure
```

The command line prints one panel per agent attempt (what it received and produced, its duration
and tokens) and then the outcome: the decision, headline, the model's summary (labelled
unverified), reason codes, information requests, guardrail result and score, or the escalation
reason. The sample cases and their expected outcomes:

| Case | Expected outcome |
|---|---|
| APP-001 | Approve, score 0 |
| APP-002 | Refer, score 55 |
| APP-003 | Deny, score 75 |
| APP-004 | Escalated after intake: `ESC_INCOMPLETE_APPLICATION` (three required fields missing) |
| APP-007 | Escalated after enrichment: `ESC_MISSING_RECORDS` (no claims history) |
| APP-011 | Desired: refer, score 30–40; a fire report mentions nearby equipment but does not establish the cause |
| APP-012 | Desired: refer, score 20; the loss history describes missing suppression at the time, while the application reports a later upgrade |
| APP-014 | Desired: approve, score 0; third-party delivery, seated music and nonalcoholic beer should not be treated as listed referral triggers |

These eight cases are synthetic examples in `data/applications.json` and
`data/external_records.json`. Their expectations follow the policy; a live model's findings and
memo can vary. The case IDs are kept stable so existing saved results remain identifiable. To
exercise these and additional test-only regression scenarios deterministically without credentials:

```bash
uv run pytest tests/integration/test_scenarios.py -q
```

That test uses the real service, graph, policy and records, but fakes the model responses. It
therefore checks the workflow and business outcomes, not how accurately a live model reads text.
For APP-011, APP-012 and APP-014, inspect the live trace's findings, classifications and quotes as well as the
decision. In particular, a verbatim quote proves that text exists in the record; it does not prove
that the text supports the model's interpretation. Treat unexpected interpretations as evaluation
failures to investigate, even if the pipeline accepts the quote.

Each run writes:

| Path | Contents |
|---|---|
| `artifacts/results/{case_id}/{run_id}.json` | The run's result |
| `artifacts/traces.jsonl` | One record per agent attempt, including failed and cancelled ones |
| `artifacts/checkpoints.sqlite` | LangGraph checkpoints, one thread per run (`{case_id}:{run_id}`) |

`resume` continues a run on its own thread from the last checkpoint with pending work, without
re-running completed stages. It refuses a run that never started, one that already finished, and
one checkpointed under a different policy. The policy check compares a hash of the whole
`data/policy_v1.json`, so any edit to the file counts as a different policy. Runs stopped before
the hash covered the whole file can't be resumed either; start a new run of the case.

Other commands:

```bash
uv run python scripts/cost_report.py           # cost and latency per case from the traces
uv run python scripts/smoke_langgraph.py       # library behaviour checks, offline
uv run python scripts/smoke_langgraph.py --live   # plus one small call to each model
```

With Docker, `compose.yaml` runs the same commands with `.env` and `artifacts/` mounted:

```bash
docker compose run --rm app uv run underwriting run APP-001 APP-002 APP-003 APP-004
```

### The recommendation agent on its own

The deployment runs only the recommendation agent and the guardrail. Intake, enrichment and risk
scoring run once locally, and `prepare` saves what the recommendation agent needs to
`data/risk_scoring_outputs/{case_id}.json`:

```bash
uv run python -m underwriting.deploy prepare APP-001 APP-002   # locally, up to risk scoring
uv run python -m underwriting.deploy recommend APP-002         # recommendation and guardrail
UNDERWRITING_PROVIDER=ollama uv run python -m underwriting.deploy recommend APP-002   # on-prem
```

Both commands write JSON lines to stdout: each agent attempt, then one line per case with its
outcome, each carrying the case ID and run ID. On-prem, the same input, agent and guardrail run
against a local Ollama model and results are saved to `artifacts/results/`; nothing leaves the
machine.

## Architecture

```mermaid
flowchart TD
    A[CLI] --> B[process_application]
    B --> I[Intake agent]
    I -->|valid application| E[Enrichment agent]
    I -->|blocking validation issues| H[Escalate / human review]
    E -->|required records present| R[Risk scoring agent]
    E -->|required records missing| H
    R --> N[Recommendation agent]
    N --> G[Deterministic guardrail]
    G --> F[Finalize]
    I -.->|operational failure| H
    E -.->|operational failure| H
    R -.->|operational failure| H
    N -.->|operational failure| H
    H --> F
```

- **Orchestration:** a LangGraph `StateGraph`. The four agents run in sequence, and business
  escalations (an incomplete application, missing external records) are conditional edges on the
  case data.
- **State:** one shared, checkpointed case record (`CaseState`). Each stage owns its fields, and
  each agent receives only the typed inputs it needs, never the whole record. There is no
  cross-case memory.
- **LLM and code:** the LLM reads text and writes prose: findings with verbatim quotes, claim
  classifications, the underwriter memo. Code validates the application, evaluates every policy
  rule, computes the score, applies the decision precedence and verifies every quote. The LLM
  never selects rules, routing or tools. When an input can't be established, its possible points
  give a score range; if the range crosses a decision band, the case is referred.
- **Guardrail:** a deterministic check of the proposed recommendation against the policy. A
  failed check turns the decision into a referral that lists each failed check.
- **Models:** agents see only a `ModelAdapter` interface. The primary is Claude Opus 5 in
  Microsoft Foundry. When it is unavailable (timeout, connection error, rate limit or server
  error), the call goes to GPT-6.2 Sol on Amazon Bedrock, a different cloud, so the fallback
  still answers during a Foundry outage; OpenAI's own API can be selected instead. Invalid output and rejected requests are never sent to the fallback.
- **Resilience:** each agent attempt has a node timeout and up to three attempts with backoff;
  only operational failures are retried. When retries run out, the case is escalated with
  `ESC_STAGE_FAILURE`. Configuration and programming errors are not retried or escalated: they
  surface as technical failures, never as underwriting referrals.
- **Observability:** every agent attempt is written to `artifacts/traces.jsonl` with its input,
  output, duration, status and per-call token usage. With Langfuse keys set, each run is also one
  Langfuse trace, with the model calls nested under their agents. The cost report prices every
  call by the model that answered; a call that reported no usage makes the case's cost
  `unknown`, a lower bound, never zero.

```text
src/underwriting/
├── agents/         intake, enrichment, risk scoring, recommendation
├── prompts/        versioned prompt files; each attempt records its prompt version
├── models/         the model interface, Foundry, Bedrock, OpenAI and Ollama adapters, fallback, fault injection
├── graph.py        the LangGraph workflow, node wrappers, routing and error handler
├── service.py      process_application and resume_run: run identity, results, recovery
├── guardrail.py    deterministic checks of the proposed recommendation
├── policy.py       loads and validates the policy file
├── records.py      external property and claims records
├── observability.py  JSONL attempt records and Langfuse tracing
└── cli.py          the command line
```

## Fault injection

The failure demonstration times out one call: APP-002's risk scoring. The fault wraps the primary
and fallback models together, so the fallback can't rescue it, and it is raised before any model is
called, so injected failures cost nothing.

```bash
UNDERWRITING_FAULT_MODE=transient uv run underwriting run APP-002
UNDERWRITING_FAULT_MODE=persistent uv run underwriting run APP-002
```

- **Transient:** the first two risk scoring calls time out (`UNDERWRITING_FAULT_FAILURES`), the
  third succeeds, and the case completes as a referral.
- **Persistent:** every call times out. After three attempts the case is escalated for human
  review with `ESC_STAGE_FAILURE`, and the recommendation agent never runs.

## Testing

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not llm"    # offline: fakes and temporary SQLite, no network
uv run pytest -m llm -rs      # live model; skipped without the Foundry key
```

The offline suite covers each agent against the domain's expectations, every policy rule and
decision boundary, the guardrail, routing, retries and escalation, case isolation, checkpoint
recovery, tracing and cost. GitHub Actions runs Ruff and the offline suite on every push and pull
request. The live tests run only after a merge to main, with the model keys as repository secrets.

## Limitations

- **Small local models:** on-prem, the recommendation agent uses `recommendation_local_v1`, a
  prompt with the same memo contract that lists the words the summary may not use and states when
  `source_ids` must be empty. Small models still break the contract now and then (citing a claim
  ID, or a reason the case doesn't have). Such a memo is retried, and a case whose three attempts
  all fail escalates with `ESC_STAGE_FAILURE`; it never becomes a wrong decision.
- **Synthetic scope:** one restaurant location per application, a structured JSON form only, no
  premium calculation, and rules loosely modelled on practice rather than any carrier's
  guidelines.
- **Human review is a saved referral or escalation:** there is no underwriter interface and no
  pause-and-resume for a reviewer's answer.
- **Single process:** the guard against running the same run twice is in-process, and SQLite
  holds the checkpoints, so concurrent workers would need shared storage.
- **Small sample:** cost and latency come from one live run of each of three cases, which
  doesn't establish production percentiles.
- **The Bedrock fallback must be a GPT model:** the adapter sets a GPT-only option that makes the
  model follow the output schema. Changing `BEDROCK_MODEL` also needs that model's price in
  `scripts/cost_report.py`.
- **Model lifecycle:** OpenAI shuts gpt-4o down in its API on 14 January 2027. To keep using the
  `openai` fallback, set `UNDERWRITING_FALLBACK_MODEL` to its replacement, and add that model's
  price to `scripts/cost_report.py`, before then.
- **Prompt caching is disabled** for Claude, so the repeated instructions and policy are paid for
  on every call.

## Production path

Not built; the direction if this became a real service:

- **Load leveling:** a queue in front of `process_application`, acknowledging each message only
  after its result is saved, and without stacking broker retries on the graph's own retries.
- **Durable orchestration:** a workflow engine such as Temporal for long human-review waits and
  multiple workers.
- **Storage:** PostgreSQL for checkpoints and results across workers; object storage for
  documents.
- **Operations:** per-stage latency and backlog metrics, SLA alerts, the underwriter override
  rate as a quality signal, and circuit breakers on data sources.
- **Governance:** prompts, policies and models promoted through an evaluation gate, with full
  prompts and responses kept in restricted audit storage.
