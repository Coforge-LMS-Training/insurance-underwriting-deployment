import pytest
from pydantic import BaseModel

from tests.fakes import ScriptedAdapter
from underwriting.models import Prompt
from underwriting.models.fallback import FallbackAdapter
from underwriting.resilience import ModelRequestError, ModelUnavailableError, StructuredOutputError


class Answer(BaseModel):
    answer: int


PROMPT = Prompt(system="system", user="user")


async def test_unavailable_primary_falls_back_and_usage_names_the_fallback():
    primary = ScriptedAdapter("opus", [ModelUnavailableError("529 overloaded")])
    fallback = ScriptedAdapter("sonnet", [Answer(answer=4)])
    usage = []

    result = await FallbackAdapter(primary, fallback).generate(
        Answer, PROMPT, record_usage=usage.append
    )

    assert result == Answer(answer=4)
    assert fallback.prompts == [PROMPT]
    assert [u.model for u in usage] == ["sonnet"]


@pytest.mark.parametrize(
    "error", [StructuredOutputError("bad output"), ModelRequestError("401 bad key")]
)
async def test_other_failures_are_not_sent_to_the_fallback(error):
    primary = ScriptedAdapter("opus", [error])
    fallback = ScriptedAdapter("sonnet", [Answer(answer=4)])

    with pytest.raises(type(error)):
        await FallbackAdapter(primary, fallback).generate(
            Answer, PROMPT, record_usage=lambda _: None
        )

    assert fallback.prompts == []


async def test_both_unavailable_raises_for_langgraph_to_retry():
    primary = ScriptedAdapter("opus", [ModelUnavailableError("timeout")])
    fallback = ScriptedAdapter("sonnet", [ModelUnavailableError("timeout")])

    with pytest.raises(ModelUnavailableError):
        await FallbackAdapter(primary, fallback).generate(
            Answer, PROMPT, record_usage=lambda _: None
        )
