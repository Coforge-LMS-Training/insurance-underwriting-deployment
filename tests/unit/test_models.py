"""The Foundry adapter and the factory: real SDKs and LangChain, fake endpoints."""

from typing import NamedTuple

import httpx2
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from tests.fakes import ERROR_BODY, error_from, messages_response
from underwriting.config import Settings
from underwriting.errors import (
    ConfigurationError,
    InjectedTimeout,
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    is_retryable,
)
from underwriting.models import ModelAdapter, ModelUsage, Prompt, build_model_adapter
from underwriting.models.chat import ChatModelAdapter
from underwriting.models.foundry import build_foundry_adapter
from underwriting.schemas import ScoringReasoning


class Answer(BaseModel):
    answer: int


PROMPT = Prompt(system="Answer arithmetic questions.", user="What is 2 + 2?")
GPT = "us.openai.gpt-6.2-sol"
OTHER_ENDPOINT = "https://other.services.ai.azure.com/anthropic/"
SETTINGS_ENDPOINT = "https://test-resource.services.ai.azure.com/anthropic/v1/messages"


class _Call(NamedTuple):
    result: Answer
    usage: list[ModelUsage]


class _FailedCall(NamedTuple):
    error: Exception
    requests: list[httpx2.Request]


class _FallbackRun(NamedTuple):
    result: Answer
    requested_models: list[str]
    usage: list[ModelUsage]


class _RecordModelStarts(BaseCallbackHandler):
    def __init__(self) -> None:
        self.started = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.started += 1


def _opus(settings: Settings, client: httpx2.AsyncClient) -> ChatModelAdapter:
    return build_foundry_adapter(settings, http_client=client)


async def _generate(adapter: ModelAdapter) -> Answer:
    return await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)


def _as_node(adapter: ModelAdapter) -> RunnableLambda:
    async def node(_):
        return await _generate(adapter)

    return RunnableLambda(node)


def _raising(error_type: type[httpx2.TransportError]) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise error_type("simulated", request=request)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


def _status(status: int, requests: list) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(status, json=ERROR_BODY)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


def _recording_urls(urls: list) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        urls.append(str(request.url))
        return httpx2.Response(200, json=messages_response('{"answer": 4}'))

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


async def _failed_call(settings: Settings, status: int) -> _FailedCall:
    requests = []
    error = await error_from(_generate(_opus(settings, _status(status, requests))))
    return _FailedCall(error, requests)


# --- Foundry adapter: responses -------------------------------------------------------


@pytest.fixture
async def valid_call(settings, fake_foundry) -> _Call:
    usage = []

    result = await _opus(settings, fake_foundry.client()).generate(
        Answer, PROMPT, record_usage=usage.append
    )

    return _Call(result, usage)


async def test_foundry_adapter_valid_response_returns_parsed_answer(valid_call):
    assert valid_call.result == Answer(answer=4)


async def test_foundry_adapter_valid_response_records_usage(valid_call):
    assert valid_call.usage == [ModelUsage(model="claude-opus-5", input_tokens=12, output_tokens=5)]


@pytest.fixture
def invalid_response_adapter(settings, fake_foundry) -> ChatModelAdapter:
    fake_foundry.body = messages_response("not json at all", input_tokens=20, output_tokens=7)
    return _opus(settings, fake_foundry.client())


async def test_foundry_adapter_invalid_response_raises_structured_output_error(
    invalid_response_adapter,
):
    with pytest.raises(StructuredOutputError):
        await _generate(invalid_response_adapter)


async def test_foundry_adapter_invalid_response_records_usage_before_raising(
    invalid_response_adapter,
):
    usage = []

    await error_from(invalid_response_adapter.generate(Answer, PROMPT, record_usage=usage.append))

    assert [(u.input_tokens, u.output_tokens) for u in usage] == [(20, 7)]


# JSON cut off mid-object. LangChain's parser repairs partial JSON, so this would otherwise
# pass as a complete answer.
@pytest.fixture(params=["max_tokens", "end_turn"], ids=["max_tokens", "end_turn"])
def truncated_response_adapter(request, settings, fake_foundry) -> ChatModelAdapter:
    fake_foundry.body = messages_response('{"answer": 4', input_tokens=20, output_tokens=7) | {
        "stop_reason": request.param
    }
    return _opus(settings, fake_foundry.client())


async def test_foundry_adapter_truncated_json_raises_structured_output_error(
    truncated_response_adapter,
):
    with pytest.raises(StructuredOutputError):
        await _generate(truncated_response_adapter)


async def test_foundry_adapter_truncated_json_records_usage_before_raising(
    truncated_response_adapter,
):
    usage = []

    await error_from(truncated_response_adapter.generate(Answer, PROMPT, record_usage=usage.append))

    assert [(u.input_tokens, u.output_tokens) for u in usage] == [(20, 7)]


async def test_foundry_adapter_max_tokens_stop_with_complete_json_raises_structured_output_error(
    settings, fake_foundry
):
    fake_foundry.body = messages_response('{"answer": 4}') | {"stop_reason": "max_tokens"}
    adapter = _opus(settings, fake_foundry.client())

    with pytest.raises(StructuredOutputError, match="length"):
        await _generate(adapter)


async def test_foundry_adapter_refusal_raises_structured_output_error(settings, fake_foundry):
    fake_foundry.body = messages_response("") | {"content": [], "stop_reason": "refusal"}
    adapter = _opus(settings, fake_foundry.client())

    with pytest.raises(StructuredOutputError, match="refusal"):
        await _generate(adapter)


# --- Foundry adapter: the request it sends ---------------------------------------------


def _recording_headers(headers: dict) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        headers.update(request.headers)
        return httpx2.Response(200, json=messages_response('{"answer": 4}'))

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


async def test_foundry_adapter_request_sends_the_api_key(settings):
    headers = {}

    await _generate(_opus(settings, _recording_headers(headers)))

    assert headers["api-key"] == "test-key"


@pytest.fixture
async def request_body(settings, fake_foundry) -> dict:
    await _generate(_opus(settings, fake_foundry.client()))
    return fake_foundry.requests[0]


async def test_foundry_adapter_request_model_is_the_deployment_name(request_body):
    assert request_body["model"] == "claude-opus-5"


async def test_foundry_adapter_request_system_prompt_is_the_system_field(request_body):
    assert request_body["system"] == "Answer arithmetic questions."


async def test_foundry_adapter_request_messages_hold_only_the_user_prompt(request_body):
    assert request_body["messages"] == [{"role": "user", "content": "What is 2 + 2?"}]


async def test_foundry_adapter_request_effort_is_medium(request_body):
    assert request_body["output_config"]["effort"] == "medium"


async def test_foundry_adapter_request_output_format_is_json_schema(request_body):
    assert request_body["output_config"]["format"]["type"] == "json_schema"


async def test_foundry_adapter_request_has_no_forced_tool_choice(request_body):
    # Claude Opus 5 thinks by default, and a forced tool call doesn't work with thinking.
    assert "tool_choice" not in request_body


async def test_foundry_adapter_request_has_no_sampling_parameters(request_body):
    # Claude Opus 5 rejects sampling parameters.
    assert not {"temperature", "top_p", "top_k"} & request_body.keys()


async def test_foundry_adapter_env_base_url_set_uses_settings_endpoint(settings, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", OTHER_ENDPOINT)
    urls = []

    await _generate(_opus(settings, _recording_urls(urls)))

    assert urls == [SETTINGS_ENDPOINT]


# --- Foundry adapter: provider errors --------------------------------------------------


@pytest.fixture(
    params=[429, 500, 503, 529],
    ids=["429_rate_limited", "500_server_error", "503_unavailable", "529_overloaded"],
)
async def unavailable_call(request, settings) -> _FailedCall:
    return await _failed_call(settings, request.param)


async def test_foundry_adapter_unavailable_status_raises_model_unavailable_error(
    unavailable_call,
):
    assert isinstance(unavailable_call.error, ModelUnavailableError)


async def test_foundry_adapter_unavailable_status_error_is_retryable(unavailable_call):
    assert is_retryable(unavailable_call.error)


async def test_foundry_adapter_unavailable_status_sends_one_request(unavailable_call):
    assert len(unavailable_call.requests) == 1, "the SDK must not retry on its own"


@pytest.mark.parametrize(
    "error_type", [httpx2.ReadTimeout, httpx2.ConnectError], ids=["read_timeout", "connect"]
)
async def test_foundry_adapter_transport_failure_raises_model_unavailable_error(
    settings, error_type
):
    adapter = _opus(settings, _raising(error_type))

    with pytest.raises(ModelUnavailableError):
        await _generate(adapter)


@pytest.mark.parametrize(
    "error_type", [httpx2.ReadTimeout, httpx2.ConnectError], ids=["read_timeout", "connect"]
)
async def test_foundry_adapter_transport_failure_records_its_usage_as_unreported(
    settings, error_type
):
    # The request may have reached the model and been billed, but no usage came back.
    usage = []
    adapter = _opus(settings, _raising(error_type))

    await error_from(adapter.generate(Answer, PROMPT, record_usage=usage.append))

    assert usage == [
        ModelUsage(
            model="claude-opus-5", outcome="no_response", input_tokens=None, output_tokens=None
        )
    ]


@pytest.mark.parametrize("status", [429, 529, 401, 404])
async def test_foundry_adapter_error_response_records_the_call_with_unreported_usage(
    settings, status
):
    # An error response carries no usage; whether it was billed isn't assumed.
    usage = []
    adapter = _opus(settings, _status(status, []))

    await error_from(adapter.generate(Answer, PROMPT, record_usage=usage.append))

    assert [(u.model, u.outcome, u.input_tokens) for u in usage] == [
        ("claude-opus-5", "error_response", None)
    ]


def test_model_usage_with_only_one_token_count_is_invalid():
    with pytest.raises(ValidationError):
        ModelUsage(model="claude-opus-5", input_tokens=12, output_tokens=None)


@pytest.mark.parametrize(
    "counts",
    [
        {"input_tokens": -1, "output_tokens": 5},
        {"input_tokens": 12, "output_tokens": -1},
        {"input_tokens": 12, "output_tokens": 5, "cache_read_tokens": -1},
        {"input_tokens": 12, "output_tokens": 5, "cache_creation_tokens": -1},
    ],
    ids=["input", "output", "cache_read", "cache_creation"],
)
def test_model_usage_negative_token_count_is_invalid(counts):
    with pytest.raises(ValidationError):
        ModelUsage(model="gpt-4o", **counts)


@pytest.mark.parametrize(
    "counts",
    [
        {"input_tokens": 10, "output_tokens": 0, "cache_read_tokens": 30},
        {
            "input_tokens": 10,
            "output_tokens": 0,
            "cache_read_tokens": 6,
            "cache_creation_tokens": 6,
        },
        {"input_tokens": None, "output_tokens": None, "cache_read_tokens": 1},
    ],
    ids=["cache_read_above_input", "cache_reads_and_writes_above_input", "cache_without_input"],
)
def test_model_usage_more_cache_tokens_than_input_is_invalid(counts):
    with pytest.raises(ValidationError):
        ModelUsage(model="gpt-4o", **counts)


def test_model_usage_every_input_token_read_from_cache_is_valid():
    usage = ModelUsage(model="gpt-4o", input_tokens=30, output_tokens=0, cache_read_tokens=30)

    assert usage.cache_read_tokens == 30


def test_model_usage_failed_call_with_token_counts_is_invalid():
    with pytest.raises(ValidationError):
        ModelUsage(
            model="claude-opus-5", outcome="error_response", input_tokens=12, output_tokens=2
        )


@pytest.fixture(
    params=[400, 401, 403, 404],
    ids=["400_bad_request", "401_unauthorized", "403_forbidden", "404_unknown_deployment"],
)
async def rejected_call(request, settings) -> _FailedCall:
    return await _failed_call(settings, request.param)


async def test_foundry_adapter_rejected_status_raises_model_request_error(rejected_call):
    assert isinstance(rejected_call.error, ModelRequestError)


async def test_foundry_adapter_rejected_status_error_is_not_retryable(rejected_call):
    assert not is_retryable(rejected_call.error)


async def test_foundry_adapter_rejected_status_sends_one_request(rejected_call):
    assert len(rejected_call.requests) == 1


# --- build_model_adapter ----------------------------------------------------------------


def _model(settings: Settings, fake_foundry, fake_bedrock, **options) -> ModelAdapter:
    """Claude in Foundry with the Bedrock fallback, both behind fake endpoints."""
    return build_model_adapter(
        settings,
        http_client=fake_foundry.client(),
        bedrock_client=fake_bedrock.client(settings),
        **options,
    )


@pytest.fixture
async def overloaded_primary_run(settings, fake_foundry, fake_bedrock) -> _FallbackRun:
    fake_foundry.failing = {"claude-opus-5": 529}
    adapter = _model(settings, fake_foundry, fake_bedrock)
    usage = []

    result = await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    requested = [body["model"] for body in [*fake_foundry.requests, *fake_bedrock.requests]]
    return _FallbackRun(result, requested, usage)


async def test_build_model_adapter_primary_overloaded_returns_fallback_answer(
    overloaded_primary_run,
):
    assert overloaded_primary_run.result == Answer(answer=4)


async def test_build_model_adapter_primary_overloaded_calls_primary_then_bedrock_fallback(
    overloaded_primary_run,
):
    assert overloaded_primary_run.requested_models == ["claude-opus-5", GPT]


async def test_build_model_adapter_primary_overloaded_usage_lists_both_calls(
    overloaded_primary_run,
):
    assert [(u.model, u.outcome) for u in overloaded_primary_run.usage] == [
        ("claude-opus-5", "error_response"),
        (GPT, "response"),
    ]


async def test_build_model_adapter_primary_timeout_usage_lists_both_calls(
    settings, fake_foundry, fake_bedrock
):
    fake_foundry.timing_out = {"claude-opus-5"}
    adapter = _model(settings, fake_foundry, fake_bedrock)
    usage = []

    await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    assert [(u.model, u.input_tokens) for u in usage] == [("claude-opus-5", None), (GPT, 12)]


async def test_build_model_adapter_answering_primary_never_calls_the_fallback(
    settings, fake_foundry, fake_bedrock
):
    adapter = _model(settings, fake_foundry, fake_bedrock)

    await _generate(adapter)

    assert fake_bedrock.requests == []


@pytest.fixture
def openai_settings(settings) -> Settings:
    return settings.model_copy(update={"fallback_provider": "openai"})


async def test_build_model_adapter_openai_fallback_primary_overloaded_is_answered_by_openai(
    openai_settings, fake_foundry, fake_openai
):
    fake_foundry.failing = {"claude-opus-5": 529}
    adapter = build_model_adapter(
        openai_settings,
        http_client=fake_foundry.client(),
        openai_http_client=fake_openai.client(),
    )
    usage = []

    await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    assert [u.model for u in usage] == ["claude-opus-5", "gpt-4o"]


def test_build_model_adapter_openai_fallback_needs_no_aws_credentials(openai_settings, monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")

    build_model_adapter(openai_settings)  # raises ConfigurationError if it does


def test_build_model_adapter_openai_fallback_without_key_raises_configuration_error(
    openai_settings,
):
    settings = openai_settings.model_copy(update={"openai_api_key": None})

    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        build_model_adapter(settings)


def test_build_model_adapter_without_aws_credentials_raises_configuration_error(
    settings, monkeypatch
):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")

    with pytest.raises(ConfigurationError):
        build_model_adapter(settings)


def test_build_model_adapter_with_fallback_off_is_claude_alone_without_aws_credentials(
    settings, monkeypatch
):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    settings = settings.model_copy(update={"use_fallback": False})

    assert isinstance(build_model_adapter(settings), ChatModelAdapter)


async def test_build_model_adapter_with_fallback_off_never_calls_bedrock(
    settings, fake_foundry, fake_bedrock
):
    fake_foundry.failing = {"claude-opus-5": 529}
    settings = settings.model_copy(update={"use_fallback": False})
    adapter = _model(settings, fake_foundry, fake_bedrock)

    await error_from(_generate(adapter))

    assert fake_bedrock.requests == []


def test_build_model_adapter_ollama_provider_needs_no_cloud_credentials(monkeypatch):
    # No Foundry key or AWS login: on-prem runs make no cloud call.
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    settings = Settings(provider="ollama")

    assert build_model_adapter(settings).model == "gemma3:12b"


def test_build_model_adapter_ollama_provider_has_no_cloud_fallback(settings):
    # The fallback is on and its credentials are set, yet the local model stands alone.
    settings = settings.model_copy(update={"provider": "ollama"})

    assert isinstance(build_model_adapter(settings), ChatModelAdapter)


# --- build_model_adapter: fault injection (PLAN.md Phase 5) ------------------------------


def _faulted(settings: Settings, fake_foundry, fake_bedrock, case_id: str) -> ModelAdapter:
    settings = settings.model_copy(update={"fault_mode": "persistent"})
    return _model(settings, fake_foundry, fake_bedrock, case_id=case_id)


async def _score(adapter: ModelAdapter) -> ScoringReasoning:
    return await adapter.generate(ScoringReasoning, PROMPT, record_usage=lambda _: None)


async def test_build_model_adapter_fault_mode_times_out_app_002_risk_scoring(
    settings, fake_foundry, fake_bedrock
):
    adapter = _faulted(settings, fake_foundry, fake_bedrock, "APP-002")

    with pytest.raises(InjectedTimeout):
        await _score(adapter)


async def test_build_model_adapter_fault_mode_reaches_neither_primary_nor_fallback(
    settings, fake_foundry, fake_bedrock
):
    adapter = _faulted(settings, fake_foundry, fake_bedrock, "APP-002")

    await error_from(_score(adapter))

    assert [*fake_foundry.requests, *fake_bedrock.requests] == []


async def test_build_model_adapter_fault_mode_leaves_other_cases_alone(
    settings, fake_foundry, fake_bedrock
):
    adapter = _faulted(settings, fake_foundry, fake_bedrock, "APP-001")

    await error_from(_score(adapter))

    assert len(fake_foundry.requests) == 1


async def test_build_model_adapter_without_fault_mode_leaves_app_002_alone(
    settings, fake_foundry, fake_bedrock
):
    adapter = _model(settings, fake_foundry, fake_bedrock, case_id="APP-002")

    await error_from(_score(adapter))

    assert len(fake_foundry.requests) == 1


async def test_build_model_adapter_called_inside_a_runnable_reaches_caller_callbacks(
    settings, fake_foundry, fake_bedrock
):
    # The adapter passes no config, so callbacks in the caller's run config (for example
    # one given to graph.ainvoke) still see the call.
    node = _as_node(_model(settings, fake_foundry, fake_bedrock))
    handler = _RecordModelStarts()

    await node.ainvoke(None, config={"callbacks": [handler]})

    assert handler.started == 1


async def test_build_model_adapter_callbacks_see_the_model_call(
    settings, fake_foundry, fake_bedrock
):
    # Langfuse's handler is attached here, so only the model call is traced: it nests
    # under the agent's observation instead of under every LangChain step around it.
    handler = _RecordModelStarts()
    adapter = _model(settings, fake_foundry, fake_bedrock, callbacks=[handler])

    await _generate(adapter)

    assert handler.started == 1


async def test_build_model_adapter_callbacks_see_the_fallback_call(
    settings, fake_foundry, fake_bedrock
):
    fake_foundry.failing = {"claude-opus-5": 529}
    handler = _RecordModelStarts()
    adapter = _model(settings, fake_foundry, fake_bedrock, callbacks=[handler])

    await _generate(adapter)

    assert handler.started == 2
