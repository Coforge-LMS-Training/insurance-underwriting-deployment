from typing import NamedTuple

import pytest
from pydantic import BaseModel

from tests.fakes import ScriptedAdapter, error_from
from underwriting.models import ModelUsage, Prompt
from underwriting.models.fallback import FallbackAdapter
from underwriting.resilience import ModelRequestError, ModelUnavailableError, StructuredOutputError


class Answer(BaseModel):
    answer: int


PROMPT = Prompt(system="system", user="user")
# Failures the fallback must not rescue: bad output is retried on the primary,
# and a rejected request (bad key, unknown deployment) must surface.
NOT_UNAVAILABLE = pytest.mark.parametrize(
    "error",
    [StructuredOutputError("bad output"), ModelRequestError("401 bad key")],
    ids=["structured_output", "model_request"],
)


class _FallbackRun(NamedTuple):
    result: Answer
    fallback: ScriptedAdapter
    usage: list[ModelUsage]


def _primary(outcome: BaseModel | Exception) -> ScriptedAdapter:
    return ScriptedAdapter("opus", [outcome])


def _fallback() -> ScriptedAdapter:
    return ScriptedAdapter("sonnet", [Answer(answer=4)])


async def _generate(adapter: FallbackAdapter) -> Answer:
    return await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)


@pytest.fixture
async def unavailable_primary_run() -> _FallbackRun:
    fallback = _fallback()
    adapter = FallbackAdapter(_primary(ModelUnavailableError("529 overloaded")), fallback)
    usage = []

    result = await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    return _FallbackRun(result, fallback, usage)


async def test_fallback_adapter_primary_unavailable_returns_fallback_answer(
    unavailable_primary_run,
):
    assert unavailable_primary_run.result == Answer(answer=4)


async def test_fallback_adapter_primary_unavailable_sends_same_prompt_to_fallback(
    unavailable_primary_run,
):
    assert unavailable_primary_run.fallback.prompts == [PROMPT]


async def test_fallback_adapter_primary_unavailable_usage_names_fallback_model(
    unavailable_primary_run,
):
    assert [u.model for u in unavailable_primary_run.usage] == ["sonnet"]


@NOT_UNAVAILABLE
async def test_fallback_adapter_primary_error_not_unavailable_is_reraised(error):
    adapter = FallbackAdapter(_primary(error), _fallback())

    with pytest.raises(type(error)):
        await _generate(adapter)


@NOT_UNAVAILABLE
async def test_fallback_adapter_primary_error_not_unavailable_never_calls_fallback(error):
    fallback = _fallback()
    adapter = FallbackAdapter(_primary(error), fallback)

    await error_from(_generate(adapter))

    assert fallback.prompts == []


async def test_fallback_adapter_both_models_unavailable_raises_model_unavailable_error():
    adapter = FallbackAdapter(
        _primary(ModelUnavailableError("timeout")),
        ScriptedAdapter("sonnet", [ModelUnavailableError("timeout")]),
    )

    with pytest.raises(ModelUnavailableError):
        await _generate(adapter)
