"""The OpenAI fallback adapter: real SDK and LangChain, fake endpoint."""

from typing import NamedTuple

import pytest
from pydantic import BaseModel

from tests.fakes import FakeOpenAI, error_from, openai_response
from underwriting.config import Settings
from underwriting.errors import (
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    is_retryable,
)
from underwriting.models import ModelUsage, Prompt
from underwriting.models.chat import ChatModelAdapter
from underwriting.models.openai import build_openai_adapter, failed_response


class Answer(BaseModel):
    answer: int


PROMPT = Prompt(system="Answer arithmetic questions.", user="What is 2 + 2?")


class _Call(NamedTuple):
    result: Answer
    usage: list[ModelUsage]


def _gpt(settings: Settings, fake: FakeOpenAI) -> ChatModelAdapter:
    return build_openai_adapter(settings, http_client=fake.client())


async def _usage_of_failed_call(settings: Settings, fake: FakeOpenAI) -> list[ModelUsage]:
    usage = []
    await error_from(_gpt(settings, fake).generate(Answer, PROMPT, record_usage=usage.append))
    return usage


async def _error(settings: Settings, fake: FakeOpenAI) -> Exception:
    return await error_from(
        _gpt(settings, fake).generate(Answer, PROMPT, record_usage=lambda _: None)
    )


# --- responses ------------------------------------------------------------------------


@pytest.fixture
async def valid_call(settings, fake_openai) -> _Call:
    usage = []

    result = await _gpt(settings, fake_openai).generate(Answer, PROMPT, record_usage=usage.append)

    return _Call(result, usage)


async def test_openai_adapter_valid_response_returns_parsed_answer(valid_call):
    assert valid_call.result == Answer(answer=4)


async def test_openai_adapter_valid_response_records_usage(valid_call):
    assert valid_call.usage == [ModelUsage(model="gpt-4o", input_tokens=12, output_tokens=5)]


async def test_openai_adapter_cached_prompt_tokens_are_recorded_as_cache_reads(
    settings, fake_openai
):
    fake_openai.body = openai_response('{"answer": 4}', cached_tokens=8)
    usage = []

    await _gpt(settings, fake_openai).generate(Answer, PROMPT, record_usage=usage.append)

    assert usage[0].cache_read_tokens == 8


async def test_openai_adapter_invalid_response_raises_structured_output_error(
    settings, fake_openai
):
    fake_openai.body = openai_response('{"answer": "four"}')

    assert isinstance(await _error(settings, fake_openai), StructuredOutputError)


async def test_openai_adapter_invalid_response_records_usage_before_raising(settings, fake_openai):
    fake_openai.body = openai_response('{"answer": "four"}')

    usage = await _usage_of_failed_call(settings, fake_openai)

    assert [(u.input_tokens, u.output_tokens) for u in usage] == [(12, 5)]


async def test_openai_adapter_output_limit_with_complete_json_raises_structured_output_error(
    settings, fake_openai
):
    # Complete JSON doesn't make a cut-off answer whole: the finish reason decides.
    fake_openai.body = openai_response('{"answer": 4}', incomplete_reason="max_output_tokens")

    assert isinstance(await _error(settings, fake_openai), StructuredOutputError)


async def test_openai_adapter_response_without_usage_raises_structured_output_error(
    settings, fake_openai
):
    fake_openai.body = openai_response('{"answer": 4}', usage=False)

    assert isinstance(await _error(settings, fake_openai), StructuredOutputError)


async def test_openai_adapter_response_without_usage_records_the_call_with_unknown_tokens(
    settings, fake_openai
):
    fake_openai.body = openai_response('{"answer": 4}', usage=False)

    usage = await _usage_of_failed_call(settings, fake_openai)

    assert usage == [ModelUsage(model="gpt-4o", input_tokens=None, output_tokens=None)]


async def test_openai_adapter_refusal_raises_structured_output_error(settings, fake_openai):
    fake_openai.body = openai_response("I can't help with that.", refusal=True)

    assert isinstance(await _error(settings, fake_openai), StructuredOutputError)


# --- request --------------------------------------------------------------------------


@pytest.fixture
async def request_body(settings, fake_openai) -> dict:
    await _gpt(settings, fake_openai).generate(Answer, PROMPT, record_usage=lambda _: None)
    return fake_openai.requests[0]


async def test_openai_adapter_request_model_is_the_fallback_model(request_body):
    assert request_body["model"] == "gpt-4o"


async def test_openai_adapter_request_input_is_system_then_user(request_body):
    assert [m["role"] for m in request_body["input"]] == ["system", "user"]


async def test_openai_adapter_request_output_format_is_strict_json_schema(request_body):
    assert request_body["text"]["format"]["strict"] is True


async def test_openai_adapter_request_caps_output_tokens(settings, request_body):
    assert request_body["max_output_tokens"] == settings.max_output_tokens


async def test_openai_adapter_request_asks_openai_not_to_store_the_response(request_body):
    assert request_body["store"] is False


async def test_openai_adapter_request_goes_to_the_openai_endpoint(settings):
    urls = []

    async def record_url(request) -> None:
        urls.append(str(request.url))

    client = FakeOpenAI().client()
    client.event_hooks["request"].append(record_url)

    await build_openai_adapter(settings, http_client=client).generate(
        Answer, PROMPT, record_usage=lambda _: None
    )

    assert urls == ["https://api.openai.com/v1/responses"]


# --- failures -------------------------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 503], ids=["rate_limited", "500", "503"])
async def test_openai_adapter_unavailable_status_raises_retryable_unavailable_error(
    settings, fake_openai, status
):
    fake_openai.status = status

    error = await _error(settings, fake_openai)

    assert isinstance(error, ModelUnavailableError) and is_retryable(error)


async def test_openai_adapter_unavailable_status_sends_one_request(settings, fake_openai):
    fake_openai.status = 503

    await _error(settings, fake_openai)

    assert len(fake_openai.requests) == 1


async def test_openai_adapter_error_response_records_the_call_with_unreported_usage(
    settings, fake_openai
):
    fake_openai.status = 503

    usage = await _usage_of_failed_call(settings, fake_openai)

    assert usage == [
        ModelUsage(model="gpt-4o", outcome="error_response", input_tokens=None, output_tokens=None)
    ]


async def test_openai_adapter_timeout_raises_model_unavailable_error(settings, fake_openai):
    fake_openai.timing_out = True

    assert isinstance(await _error(settings, fake_openai), ModelUnavailableError)


async def test_openai_adapter_timeout_records_the_call_as_no_response(settings, fake_openai):
    fake_openai.timing_out = True

    usage = await _usage_of_failed_call(settings, fake_openai)

    assert [u.outcome for u in usage] == ["no_response"]


@pytest.mark.parametrize("status", [400, 401, 404], ids=["bad_request", "unauthorized", "404"])
async def test_openai_adapter_rejected_status_raises_non_retryable_request_error(
    settings, fake_openai, status
):
    fake_openai.status = status

    error = await _error(settings, fake_openai)

    assert isinstance(error, ModelRequestError) and not is_retryable(error)


# A response can report a failure in its body with HTTP status 200; langchain-openai then
# raises a plain ValueError holding the response's error.


@pytest.mark.parametrize(
    "code", ["server_error", "rate_limit_exceeded"], ids=["server_error", "rate_limited"]
)
async def test_openai_adapter_failed_response_from_an_outage_raises_retryable_unavailable_error(
    settings, fake_openai, code
):
    fake_openai.body = openai_response("", error_code=code)

    error = await _error(settings, fake_openai)

    assert isinstance(error, ModelUnavailableError) and is_retryable(error)


async def test_openai_adapter_failed_response_for_the_request_raises_non_retryable_request_error(
    settings, fake_openai
):
    fake_openai.body = openai_response("", error_code="invalid_prompt")

    error = await _error(settings, fake_openai)

    assert isinstance(error, ModelRequestError) and not is_retryable(error)


async def test_openai_adapter_failed_response_records_the_call_with_unreported_usage(
    settings, fake_openai
):
    fake_openai.body = openai_response("", error_code="server_error")

    usage = await _usage_of_failed_call(settings, fake_openai)

    assert usage == [
        ModelUsage(model="gpt-4o", outcome="error_response", input_tokens=None, output_tokens=None)
    ]


def test_openai_failed_response_check_leaves_any_other_value_error_alone():
    # A bug's ValueError must propagate, not be recorded as an outage or a rejection.
    assert failed_response(ValueError("not a response")) is None
