# Domain Guide — Restaurant BOP Underwriting

What the pipeline underwrites, what each agent does in business terms, and a full worked example. The authoritative rules are in `data/policy_v1.json`; this file explains them.

> Everything here is synthetic: invented businesses, records and underwriting rules, loosely modeled on real practice. It is not any carrier's actual guidelines.

## 1. What we are underwriting

**Line of business:** small commercial. **Product:** a Business Owner's Policy (BOP) for restaurants: one package covering property (contents, equipment, stock), general liability (injuries to customers and others) and business interruption (lost income while closed after covered damage).

**The underwriting question:** a restaurant applies for specific coverage, for example $250,000 of property coverage and $1,000,000 of liability coverage. Does the program want to insure it? The pipeline answers **approve, deny or refer**, with a risk score and reasons.

| Output | Example |
|---|---|
| Risk score | 55 / 100 |
| Recommendation | Refer |
| Reasons | Prior cooking fire; hood cleaning less frequent than required; solid-fuel cooking |
| Human review required | Yes |
| Premium | Not calculated |

**Out of scope:**
- **Pricing.** The premium comes from a separate rating process, the way a bank sets an interest rate separately from approving the loan.
- **Changing the terms.** Real underwriters often accept with modifications: lower limits, a higher deductible, or conditions such as proof of hood cleaning. Here those cases are referred to a human with the information requests the policy defines.
- **Coverage limits.** Requested limits are assumed to be within the program's supported limits.
- Businesses without commercial cooking (for example, a coffee kiosk with no hood).
- Quoting, policy issuance, liquor liability, workers' compensation, commercial auto.

## 2. Glossary

| Term | Meaning |
|---|---|
| **Appetite** | The kinds of risks a carrier wants to write. Outside appetite means a decline regardless of other merits. |
| **Coverage limits** | The maximum the policy pays, for example $250,000 for property. Requested on the application. |
| **Premium / rating** | The price of the policy and the process that sets it. Out of scope. |
| **Claims history** | The record of past insurance claims (in practice, the prior insurer's "loss runs"). |
| **Alcohol (liquor) share** | Alcohol sales as a percentage of total sales. The more of the business is alcohol, the more it behaves like a bar. |
| **Wet chemical suppression** | The automatic fire-extinguishing system in the hood over the cooking line. Restaurants without one are generally ineligible. |
| **NFPA 96** | The fire code standard for commercial kitchen exhaust. It sets how often hoods must be cleaned, based on the type of cooking. |
| **Solid-fuel cooking** | Cooking with wood or charcoal (wood-fired ovens, charcoal grills, smokers). Strictest cleaning schedule: monthly. |
| **High-volume cooking** | Charbroiling, wok cooking or 24-hour operation. Cleaning required every 3 months. |
| **PPC (Public Protection Classification)** | A 1–10 grade of the local fire department and water supply. 1 is best, 10 is unprotected. |
| **Knockout** | A condition that puts a risk outside appetite: automatic decline. |
| **Referral** | Sending a case to a human underwriter instead of deciding automatically. |
| **Information request** | A specific document or answer the underwriter needs before deciding a referred case. |

## 3. The application

The owner or broker fills out a standardized digital form, which the system receives as JSON. There's no free-text email parsing, document processing or entity matching.

```json
{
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
  "solid_fuel_cooking": true,
  "high_volume_cooking": false,
  "fire_suppression_present": true,
  "hood_cleaning_interval_months": 6,
  "prior_claims_last_3_years": 1,
  "business_description": "Full-service Italian restaurant specializing in wood-fired pizzas, with a beer and wine bar. Kitchen open until 11pm."
}
```

Every field is required (`policy_v1.json`, `application_required_fields`). A missing or invalid field is a blocking issue, and the case is escalated after intake with `ESC_INCOMPLETE_APPLICATION`. The structured fields are authoritative. `business_description` is the only free text, and it's what the intake LLM reasons about.

## 4. Agent responsibilities

| Agent | Receives | LLM reasoning step | Code | Produces |
|---|---|---|---|---|
| **Intake** | Application JSON | Read the business description and report findings, only in the intake's closed categories, each with a verbatim quote. Write a short business summary. | Validate the application against its schema; check required fields; verify each finding (below) and decide whether it raises `RT_APPLICATION_INCONSISTENCY` | `ValidatedApplication`, business summary, verified findings |
| **Enrichment** | The validated `Application` from intake | Quote the named claim when cooking equipment or suppression at the time of loss differs from today's declaration | Look up both records by `business_id`, compare the lookback count with the declared count, and verify each finding | `EnrichmentData` with records and verified findings |
| **Risk scoring** | Application + enrichment + policy | Classify claims with the generic cause code `FIRE-OTHER` as cooking-related or not, quoting the claim description; explain what drives the score | Knockouts; the six rules; quote verification; score range | `RiskAssessment` |
| **Recommendation** | Application + enrichment + assessment + policy | Write the underwriter memo: a one-sentence summary plus cited points | Decision precedence; reason codes; information requests from the policy; write the headline from the decision; validate the memo against the memo contract | `ProposedRecommendation` |
| **Guardrail** (code) | Proposed recommendation + application + enrichment + assessment | — | Check the decision against policy precedence, each reason code and memo citation against the case's recorded reasons (including applicable uncertainty reasons), and the headline against the decision | Final recommendation; a failed check forces a referral that lists what failed (policy `guardrail`) |

### Findings: the LLM reports, code decides

The intake and enrichment LLMs don't judge whether something matters. They can only report findings in the closed categories listed in `policy_v1.json` (`finding_categories`), and code checks every finding in four steps:

1. **Category:** the category is in that stage's list. Anything else is discarded.
2. **Fields:** every field the category needs is present and valid. `field` is `solid_fuel_cooking` or `high_volume_cooking`, `implied_value` is true or false, and `claim_id` names a claim in the claims history. Otherwise the finding is discarded.
3. **Quote:** the quote appears verbatim in the source text: the `business_description` for intake, or the description of the claim named by `claim_id` for enrichment. Otherwise the finding is discarded.
4. **Precondition:** the category's precondition holds against the application. Otherwise the finding is discarded.

A finding that passes all four raises the stage's trigger: `RT_APPLICATION_INCONSISTENCY` for intake, `RT_RECORDS_DISCREPANCY` for enrichment. Both lead to referral. Enrichment code also raises `RT_RECORDS_DISCREPANCY` on its own when the claims history shows more claims in the lookback period than `prior_claims_last_3_years`.

| Stage | Category | Example quote | Precondition checked by code |
|---|---|---|---|
| Intake | `cooking_type_mismatch` | "oak-fired smokers" (`field: solid_fuel_cooking`, `implied_value: true`) | `solid_fuel_cooking` is false |
| Intake | `alcohol_mismatch` | "craft cocktail menu" | `alcohol_sales_pct` is 0 |
| Intake | `dancing_entertainment` | "DJ and dancing every Saturday night" | None |
| Intake | `off_premises_catering` | "we cater weddings and corporate events" | None |
| Intake | `delivery_vehicles` | "our own delivery van covers downtown" | None |
| Enrichment | `claim_contradicts_cooking_type` | "grease fire on the charbroiler" (`field: high_volume_cooking`, `implied_value: true`) | `high_volume_cooking` is false |
| Enrichment | `claim_contradicts_fire_suppression` | "no suppression system was installed over the fryer" | `fire_suppression_present` is true |

A historical difference prompts a request to confirm the equipment or installation date. For example, a claim describing an unprotected fryer in 2024 and an application declaring hood suppression in 2026 can both be accurate.

### The underwriter memo

The memo has a fixed structure (`policy_v1.json`, `memo_contract`), so the guardrail can check it:
- `headline`: written by code from verified results: the decision, the score and the reason codes ("Refer: score 55; PRIOR_LOSSES, …"). It can't contradict the decision or name something that wasn't scored.
- `summary`: the model's one-sentence description of the case, shown apart from the headline as unverified text. Code rejects a summary that names any decision.
- `points`: each point cites at least one reason code from the case. These can be fired rules, knockouts, referral triggers or recorded uncertainty reasons. Each point also lists in `source_ids` the record or claim IDs of the uncertainty reasons it covers, and only of those whose code it cites; code rejects any other ID. A range-driven referral must cover every uncertainty reason that code recorded with a point that cites its code and lists its ID. Code compares the IDs exactly, so two unresolved claims need both claim IDs, even when one ID contains the other. The memo names the fact to verify, and code supplies the policy's information request.
- If nothing fired (a clean approve), `points` is empty.

The model returns the summary and points:

```json
{
  "summary": "The risk is concentrated in a wood-fired oven whose exhaust is cleaned every six months instead of monthly, with a related duct fire in 2025.",
  "points": [
    { "text": "The hood is cleaned every 6 months; solid-fuel cooking requires monthly cleaning.", "codes": ["HOOD_MAINTENANCE", "SOLID_FUEL_COOKING"], "source_ids": [] },
    { "text": "The building has no automatic sprinklers.", "codes": ["PROPERTY_PROTECTION"], "source_ids": [] }
  ]
}
```

Code writes the headline from the decision, score and reason codes; the summary is shown beside it, labelled as the model's unverified wording.

**The limit:** code verifies what each point cites, not whether its sentence is true. That's acceptable because the decision, the reason codes and the information requests are all produced by code; the memo only explains them.

## 5. Enrichment sources (mocked in `data/external_records.json`)

| Source | Real-world equivalent | Looked up by | What it provides |
|---|---|---|---|
| Property records | Property data vendors, ISO PPC lookup | `business_id` | Sprinklers, protection class, building age and construction |
| Claims history | Prior carrier loss runs | `business_id` | Claims with date, cause code, amount and description |

Both are required. If either has no record for the `business_id`, the case is escalated after enrichment with `ESC_MISSING_RECORDS`. A record that exists but is missing a field doesn't escalate the case: the affected rule is scored as unknown (Section 6).

Each claim must have a `claim_id`, unique within its history, and a `date_of_loss`: without them a claim can't be cited or placed in the lookback period, so a history that breaks this is invalid data, not an unknown. Any other claim field may be missing. A claim with no description still counts as a loss; with nothing to quote, a `FIRE-OTHER` claim without a description stays unclassified (10 points in `score_min`, 20 in `score_max`).

## 6. Underwriting policy v1 (summary)

**Knockouts (deny):** outside the program (ineligible class, more than one location, revenue above $5M); alcohol sales above 50%; no hood fire-suppression system (every in-scope applicant does commercial cooking).

**Referral triggers (refer):** a verified intake finding in one of the closed categories (`RT_APPLICATION_INCONSISTENCY`); a verified enrichment finding, or more claims in the records than declared (`RT_RECORDS_DISCREPANCY`). See Section 4.

**Six risk factors** (claims look back 3 years from `submitted_on`, up to and including that date; a claim dated after it isn't counted):

| Factor | Points | Source |
|---|---:|---|
| Alcohol share 15–29% / 30–50% | 5 / 15 | Application |
| Solid-fuel cooking | 10 | Application |
| Hood cleaning less frequent than required: solid fuel monthly, high volume every 3 months, otherwise every 6 months (strictest applies) | 15 | Application |
| Fewer than 3 years in business | 15 | Application |
| Weak property protection: no sprinklers, or PPC 7 or worse | 5 | Property records |
| Prior losses: cooking fire 20 each, other claims 10 each | 20 / 10 | Claims history + LLM classification |

**Bands:** 0–30 approve, 31–60 refer, 61–100 deny (score capped at 100).

**Unknowns:** a record must exist in each required source, but fields inside it may be missing. Two inputs can be unknown:
- **Prior losses:** a claim with cause code `FIRE-OTHER`, or with no cause code, is classified by the LLM with a quote. If it can't be classified, it counts 10 points in `score_min` and 20 in `score_max`.
- **Property protection:** if `sprinklered` or `protection_class` is missing and the other value doesn't already make the rule fire, the rule counts 0 in `score_min` and 5 in `score_max`.

If the capped endpoints fall in different bands, set `requires_referral` and apply decision precedence. For example, 30 confirmed points, PPC 3 and unknown sprinkler status give 30–35. With no knockout, refer and cite `UNC_SPRINKLER_STATUS` with the property record. Ask whether the building is sprinklered. Weak protection has not been established. For an unresolved loss that widens a range across bands, cite `UNC_CLAIM_CAUSE` and ask about the specific claim ID. A 65–75 range is already wholly in the deny band.

**Escalations** (`escalation_reasons`): these cases stop before a decision. They never reach the recommendation agent or the guardrail; the escalate node (code) records the code with final status "escalated for human review". Business and operational escalations are never mixed.

| Code | Kind | Stage | Information request |
|---|---|---|---|
| `ESC_INCOMPLETE_APPLICATION` | Business | Intake | Complete the missing or invalid application fields listed in the escalation. |
| `ESC_MISSING_RECORDS` | Business | Enrichment | Provide the missing property details or prior carrier claims history (loss runs). |
| `ESC_STAGE_FAILURE` | Operational | Any LLM stage | — |

**Decision precedence** (for cases that reach the recommendation agent):
1. Any knockout → **deny**.
2. `score_min` in the deny band → **deny**. Unknowns and discrepancies can only make a risk look worse, so they can't rescue it.
3. Any referral trigger, or a score range that crosses bands → **refer**.
4. Otherwise the band of the score decides.

## 7. Walkthrough: APP-002, Ember & Oak Trattoria

### Intake

**Code:** all required fields present and valid.

**LLM:** reads the description for the intake finding categories.
- "wood-fired pizzas" matches `solid_fuel_cooking: true`, so there's no `cooking_type_mismatch`.
- "beer and wine bar" isn't an `alcohol_mismatch`: alcohol is 22% of sales, not 0.
- "Kitchen open until 11pm": operating hours aren't a finding category, so there's nothing to report.
- No findings. Summary: *Full-service Italian restaurant with a wood-fired oven and a beer and wine bar.*

**Produces:** `ValidatedApplication` with the summary. Continues to enrichment.

### Enrichment

**Code:**
- **Property records:** built 1962, joisted masonry, **not sprinklered**, PPC 3.
- **Claims history:** one claim, 2025-08-14, property, cause code `FIRE-OTHER`, $18,400 paid. Description: fire originated in the exhaust duct serving the wood-burning oven, put out by the hood suppression system, smoke damage, closed 9 days.
- One claim in the lookback period; one declared. No count discrepancy.

**LLM:** reads the claim description for the enrichment finding categories. The wood-burning oven matches `solid_fuel_cooking: true`, and the fire was put out by the suppression system, which matches `fire_suppression_present: true`. No findings.

**Produces:** `EnrichmentData`. Continues to risk scoring.

### Risk scoring

**Code checks knockouts:** within the program; alcohol 22%; suppression present. All pass.

**LLM answers one question:** the claim's cause code is `FIRE-OTHER`, so code asks whether it was cooking-related. Answer: yes, quoting "exhaust duct serving the wood-burning oven". Code confirms the quote appears in the claim description.

| Factor | Evidence | Points |
|---|---|---:|
| Alcohol share | 22% | 5 |
| Solid-fuel cooking | Yes | 10 |
| Hood maintenance | Cleaned every 6 months; solid fuel requires monthly | 15 |
| Years in business | 5 | 0 |
| Property protection | Not sprinklered | 5 |
| Prior losses | One cooking fire (LLM-classified, quote verified) | 20 |
| **Total** | | **55** |

Score range 55–55, entirely in the refer band. If the LLM couldn't classify the fire, the range would be 45–55: still entirely refer.

**The domain lesson:** cleaning the hood twice a year is the normal schedule for most kitchens, but a wood-fired oven needs monthly cleaning. The duct fire last year is exactly the loss that gap produces.

### Recommendation

**Code decides:** no knockout; `score_min` 55 isn't in the deny band; no referral trigger; band → **refer**.

**Reason codes:** `PRIOR_LOSSES` (20), `HOOD_MAINTENANCE` (15), `SOLID_FUEL_COOKING` (10), `LIQUOR_SHARE` (5), `PROPERTY_PROTECTION` (5).

**Information requests** (from the policy, for the factors that fired): hood cleaning records for the last 12 months; the cause of the claim and corrective actions; the solid-fuel appliance and exhaust arrangement; the food vs alcohol sales breakdown; fire protection and sprinkler plans.

**Memo** (code's headline from the decision, score and reason codes, then the LLM's summary and cited points):
- **Headline:** Refer: score 55; PRIOR_LOSSES, HOOD_MAINTENANCE, SOLID_FUEL_COOKING, LIQUOR_SHARE, PROPERTY_PROTECTION
- **Summary** (model-written, unverified): The risk is concentrated in a wood-fired oven whose exhaust is cleaned every six months instead of monthly, with a related duct fire in 2025.
- A fire in August 2025 started in the exhaust duct serving the wood-burning oven; $18,400 paid, closed 9 days. `PRIOR_LOSSES`, `SOLID_FUEL_COOKING`
- The hood is cleaned every 6 months; solid-fuel cooking requires monthly cleaning. `HOOD_MAINTENANCE`, `SOLID_FUEL_COOKING`
- Alcohol is 22% of sales. `LIQUOR_SHARE`
- The building has no automatic sprinklers. `PROPERTY_PROTECTION`

**Guardrail:** decision matches the precedence; every reason code corresponds to a factor that fired; every memo point cites only codes that fired. **Final: REFER.**

## 8. Test cases

| Case | Business | Key facts | Score | Outcome |
|---|---|---|---:|---|
| APP-001 | Harbor Street Café | No alcohol, electric cooking under a hood with wet chemical suppression, 8 years, sprinklered, PPC 2, no claims | 0 | **Approve** |
| APP-002 | Ember & Oak Trattoria | The walkthrough above | 55 | **Refer** |
| APP-003 | Night Owl Grill & Tap | Alcohol 38%, charcoal grill and charbroiler, cleaned every 3 months (monthly required), 2 years in business, a 2025 cooking fire | 75 | **Deny** |
| APP-004 | Golden Lantern Kitchen | Revenue, alcohol share and hood cleaning interval missing | — | **Escalated after intake** (`ESC_INCOMPLETE_APPLICATION`) |
| Fault injection | APP-002 | Risk scoring call raises `InjectedTimeout` | — | Transient: recovers to refer. Persistent: retries, then escalates (`ESC_STAGE_FAILURE`) |

Unit tests with inline inputs cover:
- each knockout;
- each finding category, raising its stage's trigger;
- a finding whose quote doesn't verify, or whose precondition fails, is discarded;
- an undeclared claim (more claims in the lookback than `prior_claims_last_3_years`) raises `RT_RECORDS_DISCREPANCY`;
- a missing property or claims history record gives `ESC_MISSING_RECORDS`;
- a missing sprinkler value widens the score range by 5 at the top only;
- memo validation rejects a point with no code, or with a code that didn't fire.

## 9. Alignment with the assignment

- Each agent is a standalone function with an LLM reasoning step that has a specific, checkable job (Section 4).
- Each has a unit test with a hardcoded, known input; the walkthrough above gives the expected results.
- APP-001 to APP-003 run through all four agents and cover approve, refer and deny.
- The failure is a timeout in the risk scoring agent's call on a specific case (APP-002), as the lab suggests.

## 10. Possible enhancements (not in scope)

Broker emails with free-text extraction; business registry, health inspection and web-presence lookups; operating hours and entertainment rules; coverage limit checks. The agent boundaries and policy format allow adding these without changing the pipeline.

## 11. Real-world grounding

The synthetic rules borrow their shape from public sources:
- NFPA 96 cleaning schedule by cooking type: [California Mechanical Code 514.3 (adopts NFPA 96 Table 11.4)](https://gocodebook.com/library/us/ca/ca-mechanical-code/e/2022/chapter-5-exhaust-systems/514.3-inspection-for-grease-buildup.-the-entire-exhaust), [Kansas State Fire Marshal summary](https://firemarshal.ks.gov/DocumentCenter/View/1531/Hood-Suppression-Systems).
- Restaurant BOP appetite examples (alcohol share limits, suppression requirements): [PHLY BOP Restaurants](https://www.phly.com/Files/PHLY%20BOP%20-%20Restaurants-main36-21894.pdf), [Coterie](https://coterieinsurance.com/blog/restaurant-insurance-with-coterie-insurance), [USLI Restaurant factsheet](https://underwritingupdates.usli.com/wp-content/uploads/2025/02/Restaurant-Hit-Zone-Factsheet.pdf).
- Public Protection Classification: [Verisk PPC FAQ](https://www.verisk.com/resources/faqs/public-protection-classification-ppc-program/).
