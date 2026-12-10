"""The Bedrock fallback adapter: real AWS SDK and LangChain, fake endpoint."""

import json
from typing import NamedTuple

import pytest
from botocore.exceptions import EndpointConnectionError, NoCredentialsError
from pydantic import BaseModel

from tests.fakes import FakeBedrock, converse_response, error_from
from underwriting.config import Settings
from underwriting.errors import (
    ConfigurationError,
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    is_retryable,
)
from underwriting.models import ModelUsage, Prompt
from underwriting.models.bedrock import bedrock_client, build_bedrock_adapter
from underwriting.models.chat import ChatModelAdapter
from underwriting.schemas import Text


class Answer(BaseModel):
    answer: int


class Note(BaseModel):
    text: Text


GPT = "us.openai.gpt-6.2-sol"
PROMPT = Prompt(system="Answer arithmetic questions.", user="What is 2 + 2?")


class _Call(NamedTuple):
    result: Answer
    usage: list[ModelUsage]


def _gpt(settings: Settings, fake: FakeBedrock) -> ChatModelAdapter:
    return build_bedrock_adapter(settings, client=fake.client(settings))


async def _usage_of_failed_call(settings: Settings, fake: FakeBedrock) -> list[ModelUsage]:
    usage = []
    await error_from(_gpt(settings, fake).generate(Answer, PROMPT, record_usage=usage.append))
    return usage


async def _error(
    settings: Settings, fake: FakeBedrock, schema: type[BaseModel] = Answer
) -> Exception:
    return await error_from(
        _gpt(settings, fake).generate(schema, PROMPT, record_usage=lambda _: None)
    )


# --- responses ------------------------------------------------------------------------


@pytest.fixture
async def valid_call(settings, fake_bedrock) -> _Call:
    usage = []

    result = await _gpt(settings, fake_bedrock).generate(Answer, PROMPT, record_usage=usage.append)

    return _Call(result, usage)


async def test_bedrock_adapter_valid_response_returns_parsed_answer(valid_call):
    assert valid_call.result == Answer(answer=4)


async def test_bedrock_adapter_valid_response_records_usage(valid_call):
    assert valid_call.usage == [ModelUsage(model=GPT, input_tokens=12, output_tokens=5)]


async def test_bedrock_adapter_cached_prompt_tokens_are_counted_within_the_input(
    settings, fake_bedrock
):
    fake_bedrock.body = converse_response('{"answer": 4}', cached_tokens=8)
    usage = []

    await _gpt(settings, fake_bedrock).generate(Answer, PROMPT, record_usage=usage.append)

    assert (usage[0].input_tokens, usage[0].cache_read_tokens) == (12, 8)


async def test_bedrock_adapter_invalid_response_raises_structured_output_error(
    settings, fake_bedrock
):
    fake_bedrock.body = converse_response('{"answer": "four"}')

    assert isinstance(await _error(settings, fake_bedrock), StructuredOutputError)


async def test_bedrock_adapter_invalid_response_records_usage_before_raising(
    settings, fake_bedrock
):
    fake_bedrock.body = converse_response('{"answer": "four"}')

    usage = await _usage_of_failed_call(settings, fake_bedrock)

    assert [(u.input_tokens, u.output_tokens) for u in usage] == [(12, 5)]


async def test_bedrock_adapter_blank_text_raises_structured_output_error(settings, fake_bedrock):
    # The schema sent has no patterns; validating the answer still enforces them.
    fake_bedrock.body = converse_response('{"text": " "}')

    assert isinstance(await _error(settings, fake_bedrock, Note), StructuredOutputError)


@pytest.mark.parametrize(
    "stop_reason", ["max_tokens", "content_filtered"], ids=["output_limit", "content_filter"]
)
async def test_bedrock_adapter_unfinished_answer_with_complete_json_raises_structured_output_error(
    settings, fake_bedrock, stop_reason
):
    # Complete JSON doesn't make a cut-off answer whole: the finish reason decides.
    fake_bedrock.body = converse_response('{"answer": 4}', stop_reason=stop_reason)

    assert isinstance(await _error(settings, fake_bedrock), StructuredOutputError)


# --- request --------------------------------------------------------------------------


@pytest.fixture
async def request_body(settings, fake_bedrock) -> dict:
    await _gpt(settings, fake_bedrock).generate(Answer, PROMPT, record_usage=lambda _: None)
    return fake_bedrock.requests[0]


def _sent_schema(body: dict) -> dict:
    return json.loads(body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])


async def test_bedrock_adapter_request_model_is_the_fallback_model(request_body):
    assert request_body["model"] == GPT


async def test_bedrock_adapter_request_separates_system_from_user(request_body):
    sent = (request_body["system"][0]["text"], request_body["messages"][0]["content"][0]["text"])

    assert sent == (PROMPT.system, PROMPT.user)


async def test_bedrock_adapter_request_schema_is_enforced_strictly(request_body):
    assert request_body["additionalModelRequestFields"]["text"]["format"]["strict"] is True


async def test_bedrock_adapter_request_schema_allows_no_extra_fields(request_body):
    # Bedrock rejects a schema that doesn't say so.
    assert _sent_schema(request_body)["additionalProperties"] is False


async def test_bedrock_adapter_request_schema_has_no_patterns(settings, fake_bedrock):
    await error_from(
        _gpt(settings, fake_bedrock).generate(Note, PROMPT, record_usage=lambda _: None)
    )

    assert "pattern" not in _sent_schema(fake_bedrock.requests[0])["properties"]["text"]


async def test_bedrock_adapter_request_caps_output_tokens(settings, request_body):
    assert request_body["inferenceConfig"]["maxTokens"] == settings.max_output_tokens


# --- client ---------------------------------------------------------------------------


def test_bedrock_client_uses_the_configured_region(settings):
    settings = settings.model_copy(update={"aws_region": "us-west-2"})

    assert bedrock_client(settings).meta.region_name == "us-west-2"


def test_bedrock_client_read_timeout_is_the_request_timeout(settings):
    assert bedrock_client(settings).meta.config.read_timeout == settings.request_timeout_s


def test_bedrock_client_without_credentials_raises_configuration_error(settings, monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")

    with pytest.raises(ConfigurationError, match="UNDERWRITING_USE_FALLBACK"):
        bedrock_client(settings)


def test_bedrock_client_unknown_profile_raises_configuration_error(settings, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "no-such-profile")

    with pytest.raises(ConfigurationError, match="no-such-profile"):
        bedrock_client(settings)


# --- failures -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [408, 424, 429, 500, 502, 503],
    ids=["model_timeout", "model_error", "throttled", "500", "502", "503"],
)
async def test_bedrock_adapter_unavailable_status_raises_retryable_unavailable_error(
    settings, fake_bedrock, status
):
    fake_bedrock.status = status

    error = await _error(settings, fake_bedrock)

    assert isinstance(error, ModelUnavailableError) and is_retryable(error)


async def test_bedrock_adapter_unavailable_status_sends_one_request(settings, fake_bedrock):
    fake_bedrock.status = 503

    await _error(settings, fake_bedrock)

    assert len(fake_bedrock.requests) == 1


async def test_bedrock_adapter_error_response_records_the_call_with_unreported_usage(
    settings, fake_bedrock
):
    fake_bedrock.status = 503

    usage = await _usage_of_failed_call(settings, fake_bedrock)

    assert usage == [
        ModelUsage(model=GPT, outcome="error_response", input_tokens=None, output_tokens=None)
    ]


async def test_bedrock_adapter_timeout_raises_model_unavailable_error(settings, fake_bedrock):
    fake_bedrock.timing_out = True

    assert isinstance(await _error(settings, fake_bedrock), ModelUnavailableError)


async def test_bedrock_adapter_timeout_records_the_call_as_no_response(settings, fake_bedrock):
    fake_bedrock.timing_out = True

    usage = await _usage_of_failed_call(settings, fake_bedrock)

    assert [u.outcome for u in usage] == ["no_response"]


@pytest.mark.parametrize("status", [400, 403, 404], ids=["bad_request", "access_denied", "404"])
async def test_bedrock_adapter_rejected_status_raises_non_retryable_request_error(
    settings, fake_bedrock, status
):
    fake_bedrock.status = status

    error = await _error(settings, fake_bedrock)

    assert isinstance(error, ModelRequestError) and not is_retryable(error)


@pytest.mark.parametrize(
    "sdk_error, expected",
    [
        (EndpointConnectionError(endpoint_url="https://bedrock"), ModelUnavailableError),
        (NoCredentialsError(), ModelRequestError),
    ],
    ids=["no_connection", "credentials_lost"],
)
async def test_bedrock_adapter_error_before_sending_raises_the_matching_pipeline_error(
    settings, sdk_error, expected
):
    def fail(**_kwargs):
        raise sdk_error

    client = bedrock_client(settings)
    client.meta.events.register("before-call.bedrock-runtime.Converse", fail)
    adapter = build_bedrock_adapter(settings, client=client)

    error = await error_from(adapter.generate(Answer, PROMPT, record_usage=lambda _: None))

    assert isinstance(error, expected)
