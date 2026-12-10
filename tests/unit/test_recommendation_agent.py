import asyncio
import json
import re

import pytest
from dotenv import load_dotenv

from tests.fakes import ScriptedAdapter, error_from
from underwriting.agents.recommendation import (
    DECISION_WORDS,
    LOCAL_PROMPT_VERSION,
    PROMPT_VERSION,
    PROMPTS_DIR,
    prompt_version_for,
    recommendation_agent,
)
from underwriting.config import Settings
from underwriting.errors import StructuredOutputError
from underwriting.models import ModelAdapter, build_model_adapter
from underwriting.policy import load_policy
from underwriting.schemas import (
    Application,
    ClaimsHistory,
    EnrichmentData,
    Memo,
    MemoPoint,
    PropertyRecord,
    ProposedRecommendation,
    RiskAssessment,
    RuleResult,
    UnknownInput,
    ValidatedApplication,
)

POLICY = load_policy()
DESCRIPTION = (
    "Full-service Italian restaurant specializing in wood-fired pizzas, "
    "with a beer and wine bar. Kitchen open until 11pm."
)
# The DOMAIN.md Section 7 application (APP-002).
APPLICATION = Application.model_validate(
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
        "solid_fuel_cooking": True,
        "high_volume_cooking": False,
        "fire_suppression_present": True,
        "hood_cleaning_interval_months": 6,
        "prior_claims_last_3_years": 1,
        "business_description": DESCRIPTION,
    }
)
SUMMARY = "Full-service Italian restaurant with a wood-fired oven and a beer and wine bar."

# Rule points as (points_min, points_max), in policy order.
APP_002_POINTS = {
    "LIQUOR_SHARE": (5, 5),
    "SOLID_FUEL_COOKING": (10, 10),
    "HOOD_MAINTENANCE": (15, 15),
    "NEW_VENTURE": (0, 0),
    "PROPERTY_PROTECTION": (5, 5),
    "PRIOR_LOSSES": (20, 20),
}
NOTHING_FIRED = dict.fromkeys(APP_002_POINTS, (0, 0))
APP_003_POINTS = APP_002_POINTS | {
    "LIQUOR_SHARE": (15, 15),
    "NEW_VENTURE": (15, 15),
    "PROPERTY_PROTECTION": (0, 0),
}
# 20 points, in the approve band.
LOW_SCORE = NOTHING_FIRED | {"LIQUOR_SHARE": (5, 5), "HOOD_MAINTENANCE": (15, 15)}
# 30 verified points plus unknown sprinkler status: 30-35 crosses approve and refer.
SPRINKLER_UNKNOWN = APP_002_POINTS | {"PROPERTY_PROTECTION": (0, 5), "PRIOR_LOSSES": (0, 0)}
UNKNOWN_SPRINKLERS = UnknownInput(
    rule_id="PROPERTY_PROTECTION", reason_code="UNC_SPRINKLER_STATUS", source_id="PROP-BUS-002"
)
# APP-002 with its fire unclassified: 45-55, all in the refer band.
FIRE_UNKNOWN = APP_002_POINTS | {"PRIOR_LOSSES": (10, 20)}
UNKNOWN_FIRE = UnknownInput(
    rule_id="PRIOR_LOSSES", reason_code="UNC_CLAIM_CAUSE", source_id="CLM-002-01"
)
UNKNOWN_SECOND_FIRE = UNKNOWN_FIRE.model_copy(update={"source_id": "CLM-002-02"})
# Two unclassified fires and nothing else: 20-40 crosses approve and refer.
TWO_FIRES_UNKNOWN = NOTHING_FIRED | {"PRIOR_LOSSES": (20, 40)}
# APP-003's answers with an unclassified fire: 65-75, all in the deny band.
DENY_RANGE = APP_003_POINTS | {"PRIOR_LOSSES": (10, 20)}
APP_002_REASON_CODES = [
    "PRIOR_LOSSES",
    "HOOD_MAINTENANCE",
    "SOLID_FUEL_COOKING",
    "LIQUOR_SHARE",
    "PROPERTY_PROTECTION",
]


def _assessment(
    points: dict[str, tuple[int, int]] = APP_002_POINTS,
    *,
    knockouts: tuple[str, ...] = (),
    unknowns: tuple[UnknownInput, ...] = (),
) -> RiskAssessment:
    """An assessment with these rule points; scores and referral follow from the policy."""
    score_min = min(POLICY.score_cap, sum(low for low, _ in points.values()))
    score_max = min(POLICY.score_cap, sum(high for _, high in points.values()))
    return RiskAssessment(
        knockouts=list(knockouts),
        rule_results=[
            RuleResult(rule_id=rule_id, points_min=low, points_max=high)
            for rule_id, (low, high) in points.items()
        ],
        classifications=[],
        discarded_classifications=[],
        unknowns=list(unknowns),
        score_min=score_min,
        score_max=score_max,
        requires_referral=POLICY.band(score_min) != POLICY.band(score_max),
        explanation="Code and model explanation of the score.",
        explanation_source="model",
    )


def _flat(score: int) -> dict[str, tuple[int, int]]:
    """Points that total exactly `score`, for band boundaries."""
    return NOTHING_FIRED | {"PRIOR_LOSSES": (score, score)}


def _validated(*triggers: str) -> ValidatedApplication:
    return ValidatedApplication(
        application=APPLICATION,
        business_summary=SUMMARY,
        findings=[],
        discarded_findings=[],
        referral_triggers=list(triggers),
    )


def _enrichment(*triggers: str) -> EnrichmentData:
    """Both records found, no claims in the lookback; recommendation reads the triggers."""
    return EnrichmentData(
        property_record=PropertyRecord(record_id="PROP-BUS-002", sprinklered=False),
        claims_history=ClaimsHistory(record_id="LOSS-BUS-002", claims=[]),
        missing_sources=[],
        claims_in_lookback=[],
        undeclared_claims=0,
        findings=[],
        discarded_findings=[],
        referral_triggers=list(triggers),
    )


MEMO_SUMMARY = "The case summary in one sentence."


def _memo(*codes: str) -> Memo:
    """A memo with one point citing each code."""
    return Memo(
        summary=MEMO_SUMMARY,
        points=[
            MemoPoint(text=f"The facts behind {code}.", codes=[code], source_ids=[])
            for code in codes
        ],
    )


def _uncertainty_memo(*unknowns: UnknownInput) -> Memo:
    """A memo with one point per unknown input, naming the record or claim to verify."""
    return Memo(
        summary=MEMO_SUMMARY,
        points=[
            MemoPoint(
                text=f"Verify {u.source_id}.", codes=[u.reason_code], source_ids=[u.source_id]
            )
            for u in unknowns
        ],
    )


def _model(*outcomes: Memo | Exception) -> ScriptedAdapter:
    return ScriptedAdapter("opus", list(outcomes))


async def _recommend(
    assessment: RiskAssessment | None = None,
    model: ModelAdapter | None = None,
    *,
    intake_triggers: tuple[str, ...] = (),
    enrichment_triggers: tuple[str, ...] = (),
    **options,
) -> ProposedRecommendation:
    return await recommendation_agent(
        _validated(*intake_triggers),
        _enrichment(*enrichment_triggers),
        assessment or _assessment(),
        policy=POLICY,
        model=model or _model(_memo(*APP_002_REASON_CODES)),
        record_usage=lambda _: None,
        **options,
    )


# Decision precedence (policy decision_precedence)


@pytest.mark.parametrize(
    "assessment, triggers, memo, expected",
    [
        (_assessment(), (), _memo(), "refer"),
        (_assessment(NOTHING_FIRED), (), _memo(), "approve"),
        (_assessment(APP_003_POINTS), (), _memo(), "deny"),
        (
            _assessment(LOW_SCORE, knockouts=("KO_ALCOHOL_OVER_50",)),
            (),
            _memo(),
            "deny",
        ),
        (
            _assessment(DENY_RANGE, unknowns=(UNKNOWN_FIRE,)),
            ("RT_RECORDS_DISCREPANCY",),
            _memo(),
            "deny",
        ),
        (_assessment(LOW_SCORE), ("RT_APPLICATION_INCONSISTENCY",), _memo(), "refer"),
        (
            _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,)),
            (),
            _uncertainty_memo(UNKNOWN_SPRINKLERS),
            "refer",
        ),
        (_assessment(_flat(30)), (), _memo("PRIOR_LOSSES"), "approve"),
        (_assessment(_flat(31)), (), _memo(), "refer"),
        (_assessment(_flat(60)), (), _memo(), "refer"),
        (_assessment(_flat(61)), (), _memo(), "deny"),
    ],
    ids=[
        "app_002_refer_band",
        "app_001_nothing_fired_approves",
        "app_003_deny_band",
        "knockout_denies_a_low_score",
        "score_min_in_deny_band_overrides_trigger",
        "trigger_refers_an_approve_band_score",
        "range_across_bands_refers",
        "score_30_approves",
        "score_31_refers",
        "score_60_refers",
        "score_61_denies",
    ],
)
async def test_recommendation_decision_follows_precedence(assessment, triggers, memo, expected):
    recommendation = await _recommend(assessment, _model(memo), intake_triggers=triggers)

    assert recommendation.decision == expected


async def test_recommendation_enrichment_trigger_refers_an_approve_band_score():
    recommendation = await _recommend(
        _assessment(LOW_SCORE),
        _model(_memo()),
        enrichment_triggers=("RT_RECORDS_DISCREPANCY",),
    )

    assert recommendation.decision == "refer"


@pytest.mark.parametrize(
    "update",
    [
        {"missing_sources": ["claims_history"]},
        {"property_record": None},
        {"claims_history": None},
        {"claims_in_lookback": None},
    ],
    ids=["missing_source_listed", "no_property_record", "no_claims_history", "no_lookback"],
)
async def test_recommendation_incomplete_enrichment_raises_value_error(update):
    # A contradictory handoff: a case without both records should have escalated.
    enrichment = _enrichment().model_copy(update=update)

    with pytest.raises(ValueError):
        await recommendation_agent(
            _validated(),
            enrichment,
            _assessment(NOTHING_FIRED),
            policy=POLICY,
            model=_model(_memo()),
            record_usage=lambda _: None,
        )


# Reason codes


async def test_recommendation_app_002_reason_codes_match_domain():
    recommendation = await _recommend()

    assert recommendation.reason_codes == APP_002_REASON_CODES


async def test_recommendation_nothing_fired_has_no_reason_codes():
    recommendation = await _recommend(_assessment(NOTHING_FIRED), _model(_memo()))

    assert recommendation.reason_codes == []


async def test_recommendation_knockout_is_the_first_reason_code():
    assessment = _assessment(LOW_SCORE, knockouts=("KO_ALCOHOL_OVER_50",))

    recommendation = await _recommend(assessment, _model(_memo()))

    assert recommendation.reason_codes[0] == "KO_ALCOHOL_OVER_50"


async def test_recommendation_referral_triggers_are_reason_codes():
    recommendation = await _recommend(
        _assessment(LOW_SCORE),
        _model(_memo()),
        intake_triggers=("RT_APPLICATION_INCONSISTENCY",),
        enrichment_triggers=("RT_RECORDS_DISCREPANCY",),
    )

    assert recommendation.reason_codes[:2] == [
        "RT_APPLICATION_INCONSISTENCY",
        "RT_RECORDS_DISCREPANCY",
    ]


async def test_recommendation_rule_with_only_possible_points_is_not_a_reason_code():
    # PROPERTY_PROTECTION scores 0-5: it may fire, but it hasn't been shown to.
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_SPRINKLERS)))

    assert "PROPERTY_PROTECTION" not in recommendation.reason_codes


# Uncertainty reasons (policy unknown_handling)


async def test_recommendation_range_driven_referral_cites_uncertainty_reason():
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_SPRINKLERS)))

    assert recommendation.uncertainty_reasons == [UNKNOWN_SPRINKLERS]


async def test_recommendation_range_driven_referral_lists_uncertainty_reason_code():
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_SPRINKLERS)))

    assert "UNC_SPRINKLER_STATUS" in recommendation.reason_codes


@pytest.mark.parametrize(
    "assessment, triggers, memo",
    [
        (_assessment(DENY_RANGE, unknowns=(UNKNOWN_FIRE,)), (), _memo()),
        (
            _assessment(FIRE_UNKNOWN, unknowns=(UNKNOWN_FIRE,)),
            ("RT_APPLICATION_INCONSISTENCY",),
            _memo(),
        ),
        (_assessment(FIRE_UNKNOWN, unknowns=(UNKNOWN_FIRE,)), (), _memo()),
    ],
    ids=["range_within_deny_band", "trigger_referral_range_within_band", "range_within_refer_band"],
)
async def test_recommendation_range_within_one_band_cites_no_uncertainty_reason(
    assessment, triggers, memo
):
    recommendation = await _recommend(assessment, _model(memo), intake_triggers=triggers)

    assert recommendation.uncertainty_reasons == []


# Information requests (policy information_requests)


async def test_recommendation_referral_requests_follow_reason_codes():
    recommendation = await _recommend()

    assert [r.code for r in recommendation.information_requests] == APP_002_REASON_CODES


async def test_recommendation_request_text_comes_from_policy():
    recommendation = await _recommend()

    assert (
        recommendation.information_requests[0].request
        == (POLICY.information_requests["PRIOR_LOSSES"])
    )


async def test_recommendation_sprinkler_uncertainty_requests_sprinkler_status():
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_SPRINKLERS)))

    assert [r.request for r in recommendation.information_requests if r.code.startswith("UNC")] == [
        "Confirm whether the building is sprinklered."
    ]


async def test_recommendation_claim_uncertainty_request_names_the_claim():
    # 15 verified points plus one unclassified fire: 25-35 crosses approve and refer.
    points = LOW_SCORE | {"LIQUOR_SHARE": (0, 0), "PRIOR_LOSSES": (10, 20)}
    assessment = _assessment(points, unknowns=(UNKNOWN_FIRE,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_FIRE)))

    assert [r.request for r in recommendation.information_requests if r.code.startswith("UNC")] == [
        POLICY.information_requests["UNC_CLAIM_CAUSE"].replace("{claim_id}", "CLM-002-01")
    ]


@pytest.mark.parametrize(
    "assessment, memo",
    [
        (_assessment(LOW_SCORE), _memo("HOOD_MAINTENANCE")),
        (_assessment(APP_003_POINTS), _memo("PRIOR_LOSSES")),
    ],
    ids=["approve", "deny"],
)
async def test_recommendation_decision_other_than_refer_has_no_information_requests(
    assessment, memo
):
    recommendation = await _recommend(assessment, _model(memo))

    assert recommendation.information_requests == []


# Memo contract (policy memo_contract)


async def test_recommendation_keeps_valid_memo():
    memo = _memo("HOOD_MAINTENANCE", "PRIOR_LOSSES")

    recommendation = await _recommend(model=_model(memo))

    assert recommendation.memo == memo


@pytest.mark.parametrize(
    "assessment, headline",
    [
        (
            _assessment(),
            "Refer: score 55; PRIOR_LOSSES, HOOD_MAINTENANCE, SOLID_FUEL_COOKING, "
            "LIQUOR_SHARE, PROPERTY_PROTECTION",
        ),
        (
            _assessment(APP_003_POINTS),
            "Deny: score 75; PRIOR_LOSSES, LIQUOR_SHARE, HOOD_MAINTENANCE, NEW_VENTURE, "
            "SOLID_FUEL_COOKING",
        ),
        (_assessment(NOTHING_FIRED), "Approve: score 0; no risk factor fired"),
    ],
    ids=["refer", "deny", "approve"],
)
async def test_recommendation_headline_states_the_code_decision_score_and_reasons(
    assessment, headline
):
    recommendation = await _recommend(assessment, _model(_memo()))

    assert recommendation.headline == headline


async def test_recommendation_headline_states_a_score_range():
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    recommendation = await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_SPRINKLERS)))

    assert recommendation.headline.startswith("Refer: score 30-35; ")


async def test_recommendation_approval_headline_ignores_a_summary_saying_decline():
    # "Decline" isn't a decision word the summary check knows, so this memo is accepted.
    memo = Memo(summary="Decline coverage for this applicant.", points=[])

    recommendation = await _recommend(_assessment(NOTHING_FIRED), _model(memo))

    assert recommendation.headline == "Approve: score 0; no risk factor fired"


@pytest.mark.parametrize(
    "memo",
    [
        Memo(summary="Do not approve this application.", points=[]),
        Memo(summary="Referred because the kitchen risks add up.", points=[]),
        Memo(summary="A denial is likely.", points=[]),
        Memo(summary="See below.", points=[MemoPoint(text="No code.", codes=[], source_ids=[])]),
        _memo("NEW_VENTURE"),
        _memo("KO_ALCOHOL_OVER_50"),
        _memo("UNC_SPRINKLER_STATUS"),
    ],
    ids=[
        "summary_negates_a_decision",
        "summary_names_the_decision",
        "summary_names_another_decision",
        "point_cites_no_code",
        "point_cites_rule_that_did_not_fire",
        "point_cites_knockout_that_did_not_fire",
        "point_cites_uncertainty_not_recorded",
    ],
)
async def test_recommendation_invalid_memo_raises_structured_output_error(memo):
    with pytest.raises(StructuredOutputError):
        await _recommend(model=_model(memo))


async def test_recommendation_range_driven_memo_omitting_uncertainty_reason_is_rejected():
    assessment = _assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,))

    with pytest.raises(StructuredOutputError):
        await _recommend(assessment, _model(_memo("HOOD_MAINTENANCE")))


async def test_recommendation_memo_omitting_one_of_two_unresolved_claims_is_rejected():
    assessment = _assessment(TWO_FIRES_UNKNOWN, unknowns=(UNKNOWN_FIRE, UNKNOWN_SECOND_FIRE))

    with pytest.raises(StructuredOutputError):
        await _recommend(assessment, _model(_uncertainty_memo(UNKNOWN_FIRE)))


async def test_recommendation_memo_naming_each_unresolved_claim_is_kept():
    assessment = _assessment(TWO_FIRES_UNKNOWN, unknowns=(UNKNOWN_FIRE, UNKNOWN_SECOND_FIRE))
    memo = _uncertainty_memo(UNKNOWN_FIRE, UNKNOWN_SECOND_FIRE)

    recommendation = await _recommend(assessment, _model(memo))

    assert recommendation.memo == memo


# Claim IDs may contain punctuation, so one can contain another: CLM-1 is inside CLM-1.2.
CLAIM_1, CLAIM_1_2 = (
    UNKNOWN_FIRE.model_copy(update={"source_id": i}) for i in ("CLM-1", "CLM-1.2")
)


def _claim_point(*source_ids: str) -> MemoPoint:
    return MemoPoint(
        text=f"Verify the cause of {' and '.join(source_ids)}.",
        codes=["UNC_CLAIM_CAUSE"],
        source_ids=list(source_ids),
    )


async def test_recommendation_memo_listing_only_a_longer_claim_id_is_rejected_for_the_shorter():
    assessment = _assessment(TWO_FIRES_UNKNOWN, unknowns=(CLAIM_1, CLAIM_1_2))
    memo = Memo(summary=MEMO_SUMMARY, points=[_claim_point("CLM-1.2")])

    with pytest.raises(StructuredOutputError):
        await _recommend(assessment, _model(memo))


async def test_recommendation_memo_listing_both_overlapping_claim_ids_is_kept():
    assessment = _assessment(TWO_FIRES_UNKNOWN, unknowns=(CLAIM_1, CLAIM_1_2))
    memo = Memo(summary=MEMO_SUMMARY, points=[_claim_point("CLM-1", "CLM-1.2")])

    recommendation = await _recommend(assessment, _model(memo))

    assert recommendation.memo == memo


# One unclassified claim in a range crossing approve and refer, so its uncertainty is a reason.
ONE_CLAIM_UNKNOWN = TWO_FIRES_UNKNOWN, (CLAIM_1,)
PRIOR_LOSSES_POINT = MemoPoint(
    text="Two fires in the lookback.", codes=["PRIOR_LOSSES"], source_ids=[]
)


async def test_recommendation_memo_listing_each_claim_on_its_uncertainty_point_is_kept():
    points, unknowns = ONE_CLAIM_UNKNOWN
    memo = Memo(summary=MEMO_SUMMARY, points=[PRIOR_LOSSES_POINT, _claim_point("CLM-1")])

    recommendation = await _recommend(_assessment(points, unknowns=unknowns), _model(memo))

    assert recommendation.memo == memo


async def test_recommendation_memo_listing_an_unrecorded_claim_id_is_rejected():
    points, unknowns = ONE_CLAIM_UNKNOWN
    memo = Memo(summary=MEMO_SUMMARY, points=[PRIOR_LOSSES_POINT, _claim_point("CLM-1", "CLM-999")])

    with pytest.raises(StructuredOutputError):
        await _recommend(_assessment(points, unknowns=unknowns), _model(memo))


async def test_recommendation_memo_listing_a_claim_id_on_a_point_not_citing_its_code_is_rejected():
    points, unknowns = ONE_CLAIM_UNKNOWN
    misplaced = PRIOR_LOSSES_POINT.model_copy(update={"source_ids": ["CLM-1"]})
    memo = Memo(summary=MEMO_SUMMARY, points=[misplaced, _claim_point("CLM-1")])

    with pytest.raises(StructuredOutputError):
        await _recommend(_assessment(points, unknowns=unknowns), _model(memo))


async def test_recommendation_memo_naming_a_claim_only_in_its_text_is_rejected():
    points, unknowns = ONE_CLAIM_UNKNOWN
    text_only = MemoPoint(
        text="Verify the cause of CLM-1.", codes=["UNC_CLAIM_CAUSE"], source_ids=[]
    )
    memo = Memo(summary=MEMO_SUMMARY, points=[PRIOR_LOSSES_POINT, text_only])

    with pytest.raises(StructuredOutputError):
        await _recommend(_assessment(points, unknowns=unknowns), _model(memo))


async def test_recommendation_clean_approve_memo_with_points_is_rejected():
    with pytest.raises(StructuredOutputError):
        await _recommend(
            _assessment(NOTHING_FIRED),
            _model(
                Memo(summary="Clean.", points=[MemoPoint(text="x", codes=["x"], source_ids=[])])
            ),
        )


async def test_recommendation_invalid_memo_records_usage_before_raising():
    usage = []

    await error_from(
        recommendation_agent(
            _validated(),
            _enrichment(),
            _assessment(),
            policy=POLICY,
            model=_model(_memo("NEW_VENTURE")),
            record_usage=usage.append,
        )
    )

    assert [u.model for u in usage] == ["opus"]


async def test_recommendation_model_error_is_reraised():
    with pytest.raises(StructuredOutputError):
        await _recommend(model=_model(StructuredOutputError("bad output")))


# Model call


async def test_recommendation_calls_model_for_a_clean_approve():
    model = _model(_memo())

    await _recommend(_assessment(NOTHING_FIRED), model)

    assert len(model.prompts) == 1


async def test_recommendation_prompt_gives_the_code_decision():
    model = _model(_memo())

    await _recommend(model=model)

    assert json.loads(model.prompts[0].user)["decision"] == "refer"


async def test_recommendation_prompt_gives_the_reason_codes():
    model = _model(_memo())

    await _recommend(model=model)

    assert json.loads(model.prompts[0].user)["reason_codes"] == APP_002_REASON_CODES


async def test_recommendation_prompt_gives_the_score_explanation_source():
    model = _model(_memo())

    await _recommend(model=model)

    assert json.loads(model.prompts[0].user)["score_explanation_source"] == "model"


async def test_recommendation_system_prompt_excludes_applicant_text():
    model = _model(_memo())

    await _recommend(model=model)

    assert SUMMARY not in model.prompts[0].system


async def test_recommendation_prompt_by_default_is_the_claude_prompt():
    model = _model(_memo())

    await _recommend(model=model)

    assert model.prompts[0].system == (PROMPTS_DIR / "recommendation_v3.md").read_text()


def test_recommendation_prompt_on_prem_is_the_local_model_prompt():
    assert prompt_version_for("ollama") == "recommendation_local_v1"


def test_recommendation_prompt_with_claude_is_the_claude_prompt():
    assert prompt_version_for("foundry") == "recommendation_v3"


async def test_recommendation_prompt_version_given_selects_its_system_prompt():
    model = _model(_memo())

    await _recommend(model=model, prompt_version=LOCAL_PROMPT_VERSION)

    assert model.prompts[0].system == (PROMPTS_DIR / f"{LOCAL_PROMPT_VERSION}.md").read_text()


BANNED_LIST = re.compile(r"any capitalization: (.*?)\. Code shows")
BOTH_PROMPTS = pytest.mark.parametrize("version", [PROMPT_VERSION, LOCAL_PROMPT_VERSION])


def _banned_in_prompt(version: str) -> list[str]:
    """The word forms this prompt tells the model never to use in the summary."""
    text = (PROMPTS_DIR / f"{version}.md").read_text()
    return BANNED_LIST.search(text).group(1).split(", ")


@BOTH_PROMPTS
@pytest.mark.parametrize(
    "decision, forms",
    [
        ("approve", ["approve", "approves", "approved", "approval"]),
        ("refer", ["refer", "refers", "referred", "referral", "referring"]),
        ("deny", ["deny", "denies", "denied", "denial"]),
    ],
    ids=["approve", "refer", "deny"],
)
def test_recommendation_prompt_lists_every_form_the_summary_check_rejects(version, decision, forms):
    # The list the model reads and the check code applies must be the same words.
    rejected = [w for w in forms if DECISION_WORDS[decision].fullmatch(w)]

    assert set(rejected) <= set(_banned_in_prompt(version))


@BOTH_PROMPTS
def test_recommendation_prompt_summary_instruction_models_no_decision_word(version):
    # v2 asked the summary to cover "referral triggers", so a clean case's "no referral
    # triggers" failed the check on every attempt. Outside the banned list and the
    # Wrong examples, the summary instruction may not use a word the check rejects.
    text = (PROMPTS_DIR / f"{version}.md").read_text()
    summary = text.split("1. summary:", 1)[1].split("2. points:", 1)[0]
    lines = [
        BANNED_LIST.sub("", line)
        for line in summary.splitlines()
        if not line.strip().startswith("Wrong:")
    ]

    assert not [line for line in lines for words in DECISION_WORDS.values() if words.search(line)]


# Live model: one call per case, shared by the tests below.


def _live_recommend(assessment: RiskAssessment) -> ProposedRecommendation:
    load_dotenv()
    settings = Settings.from_env()
    if settings.foundry_api_key is None:
        pytest.skip("ANTHROPIC_FOUNDRY_API_KEY is not set")
    model = build_model_adapter(settings)
    # The memo contract is checked inside the agent: an invalid memo raises here.
    return asyncio.run(
        recommendation_agent(
            _validated(),
            _enrichment(),
            assessment,
            policy=POLICY,
            model=model,
            record_usage=lambda _: None,
        )
    )


@pytest.fixture(scope="module")
def live_app_002() -> ProposedRecommendation:
    return _live_recommend(_assessment())


@pytest.fixture(scope="module")
def live_sprinkler_unknown() -> ProposedRecommendation:
    return _live_recommend(_assessment(SPRINKLER_UNKNOWN, unknowns=(UNKNOWN_SPRINKLERS,)))


@pytest.mark.llm
def test_live_recommendation_clean_approval_memo_keeps_the_contract():
    # APP-001's shape: nothing fired. v2's summary named "referral triggers" here every time.
    recommendation = _live_recommend(_assessment(NOTHING_FIRED))

    assert recommendation.decision == "approve" and recommendation.memo.points == []


@pytest.mark.llm
def test_live_recommendation_app_002_memo_explains_the_referral(live_app_002):
    assert len(live_app_002.memo.points) > 0


@pytest.mark.llm
def test_live_recommendation_range_driven_memo_cites_sprinkler_uncertainty(
    live_sprinkler_unknown,
):
    assert "UNC_SPRINKLER_STATUS" in {
        code for point in live_sprinkler_unknown.memo.points for code in point.codes
    }
