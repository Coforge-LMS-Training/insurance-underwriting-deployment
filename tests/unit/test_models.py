"""The Foundry adapter and the factory: real SDK and LangChain, fake endpoint."""

import httpx2
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from tests.fakes import ERROR_BODY, messages_response
from underwriting.models import ModelUsage, Prompt, build_model_adapter
from underwriting.models.foundry import build_foundry_adapter
from underwriting.resilience import (
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    is_retryable,
)


class Answer(BaseModel):
    answer: int


PROMPT = Prompt(system="Answer arithmetic questions.", user="What is 2 + 2?")


async def test_valid_response_is_parsed_and_usage_recorded(settings, fake_foundry):
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=fake_foundry.client())
    usage = []

    result = await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    assert result == Answer(answer=4)
    assert usage == [ModelUsage(model="claude-opus-5-5", input_tokens=12, output_tokens=5)]


async def test_invalid_response_records_usage_then_raises(settings, fake_foundry):
    fake_foundry.body = messages_response("not json at all", input_tokens=20, output_tokens=7)
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=fake_foundry.client())
    usage = []

    with pytest.raises(StructuredOutputError):
        await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    assert [(u.input_tokens, u.output_tokens) for u in usage] == [(20, 7)]


async def test_refusal_is_a_structured_output_error(settings, fake_foundry):
    fake_foundry.body = messages_response("") | {"content": [], "stop_reason": "refusal"}
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=fake_foundry.client())

    with pytest.raises(StructuredOutputError, match="stop_reason=refusal"):
        await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)


async def test_request_uses_structured_outputs_not_a_forced_tool_call(settings, fake_foundry):
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=fake_foundry.client())

    await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    body = fake_foundry.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "Answer arithmetic questions."
    assert body["messages"] == [{"role": "user", "content": "What is 2 + 2?"}]
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    # Claude Opus 5.5 rejects forced tool choice and sampling parameters.
    assert "tool_choice" not in body
    assert not {"temperature", "top_p", "top_k"} & body.keys()


async def test_endpoint_comes_from_settings_not_the_environment(settings, monkeypatch):
    monkeypatch.setenv(
        "ANTHROPIC_FOUNDRY_BASE_URL", "https://other.services.ai.azure.com/anthropic/"
    )
    urls = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        urls.append(str(request.url))
        return httpx2.Response(200, json=messages_response('{"answer": 4}'))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=client)
    await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    assert urls == ["https://test-resource.services.ai.azure.com/anthropic/v1/messages"]


def _raising(error_type: type[httpx2.TransportError]) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise error_type("simulated", request=request)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


def _status(status: int, requests: list) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(status, json=ERROR_BODY)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


@pytest.mark.parametrize("status", [429, 500, 503, 529])
async def test_unavailable_statuses_are_translated_and_not_retried_by_the_sdk(settings, status):
    requests = []
    adapter = build_foundry_adapter(
        settings, "claude-opus-5-5", http_client=_status(status, requests)
    )

    with pytest.raises(ModelUnavailableError) as caught:
        await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    assert is_retryable(caught.value)
    assert len(requests) == 1, "the SDK must not retry on its own"


@pytest.mark.parametrize("error_type", [httpx2.ReadTimeout, httpx2.ConnectError])
async def test_timeouts_and_connection_errors_are_unavailable(settings, error_type):
    adapter = build_foundry_adapter(settings, "claude-opus-5-5", http_client=_raising(error_type))

    with pytest.raises(ModelUnavailableError):
        await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_rejected_requests_are_not_retried(settings, status):
    requests = []
    adapter = build_foundry_adapter(
        settings, "claude-opus-5-5", http_client=_status(status, requests)
    )

    with pytest.raises(ModelRequestError) as caught:
        await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    assert not is_retryable(caught.value)
    assert len(requests) == 1


async def test_factory_falls_back_to_the_second_deployment(settings, fake_foundry):
    settings = settings.model_copy(update={"fallback_model": "claude-sonnet-5-5"})
    fake_foundry.failing = {"claude-opus-5-5": 529}
    adapter = build_model_adapter(settings, http_client=fake_foundry.client())
    usage = []

    result = await adapter.generate(Answer, PROMPT, record_usage=usage.append)

    assert result == Answer(answer=4)
    assert [body["model"] for body in fake_foundry.requests] == [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    ]
    assert [u.model for u in usage] == ["claude-sonnet-5-5"]


async def test_factory_without_fallback_calls_only_the_primary(settings, fake_foundry):
    fake_foundry.failing = {"claude-opus-5-5": 529}
    adapter = build_model_adapter(settings, http_client=fake_foundry.client())

    with pytest.raises(ModelUnavailableError):
        await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    assert len(fake_foundry.requests) == 1


class _RecordModelStarts(BaseCallbackHandler):
    def __init__(self) -> None:
        self.started = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.started += 1


async def test_callers_callbacks_reach_the_model_call(settings, fake_foundry):
    # Inside the graph, LangGraph sets the run config (with the Langfuse handler) as the
    # context; the adapter passes no config, so this proves tracing still sees the call.
    adapter = build_model_adapter(settings, http_client=fake_foundry.client())
    handler = _RecordModelStarts()

    async def node(_):
        return await adapter.generate(Answer, PROMPT, record_usage=lambda _: None)

    await RunnableLambda(node).ainvoke(None, config={"callbacks": [handler]})

    assert handler.started == 1
