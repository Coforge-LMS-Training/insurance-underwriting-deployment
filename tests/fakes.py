"""Offline fakes: model endpoints behind the real SDKs, and a scripted adapter."""

import asyncio
import json
from collections.abc import Awaitable
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx2
from botocore.awsrequest import AWSPreparedRequest, AWSResponse
from botocore.exceptions import ReadTimeoutError
from pydantic import BaseModel

from underwriting.config import Settings
from underwriting.errors import ModelUnavailableError
from underwriting.models import ModelUsage, Prompt, UsageSink
from underwriting.models.bedrock import bedrock_client

ERROR_BODY = {"type": "error", "error": {"type": "api_error", "message": "simulated"}}


async def error_from(call: Awaitable[object]) -> Exception:
    """The exception `call` raises, so tests can assert one fact about a failed call."""
    try:
        await call
    except Exception as error:
        return error
    raise AssertionError("expected the call to raise")


def messages_response(text: str, *, input_tokens: int = 12, output_tokens: int = 5) -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


@dataclass
class FakeFoundry:
    """Answers with `status` and `body`, except deployments listed in `failing` (status only)
    and in `timing_out` (no response).

    Keeps every request body, so tests can check what was sent and to which deployment.
    """

    status: int = 200
    body: dict = field(default_factory=lambda: messages_response('{"answer": 4}'))
    failing: dict[str, int] = field(default_factory=dict)
    timing_out: set[str] = field(default_factory=set)
    requests: list[dict] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if body["model"] in self.timing_out:
            raise httpx2.ReadTimeout("simulated", request=request)
        if body["model"] in self.failing:
            return httpx2.Response(self.failing[body["model"]], json=ERROR_BODY)
        return httpx2.Response(self.status, json=self.body)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))


def openai_response(
    text: str,
    *,
    incomplete_reason: str | None = None,
    refusal: bool = False,
    cached_tokens: int = 0,
    usage: bool = True,
    error_code: str | None = None,
) -> dict:
    """An OpenAI Responses API response, as the API returns it; `usage=False` omits its usage.

    With `error_code`, the response reports a failure in its body, with HTTP status 200."""
    content = (
        {"type": "refusal", "refusal": text}
        if refusal
        else {"type": "output_text", "text": text, "annotations": []}
    )
    status = "failed" if error_code else "incomplete" if incomplete_reason else "completed"
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": status,
        "error": {"code": error_code, "message": "simulated"} if error_code else None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "model": "gpt-4o-2024-08-06",
        "output": [
            {
                "type": "message",
                "id": "msg_test",
                "status": status,
                "role": "assistant",
                "content": [content],
            }
        ],
        "usage": {
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 17,
        }
        if usage
        else None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


OPENAI_ERROR_BODY = {"error": {"message": "simulated", "type": "server_error", "code": None}}


@dataclass
class FakeOpenAI:
    """The OpenAI endpoint: answers with `status` and `body`, or no response at all when
    `timing_out` is set. Keeps every request body."""

    status: int = 200
    body: dict = field(default_factory=lambda: openai_response('{"answer": 4}'))
    timing_out: bool = False
    requests: list[dict] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if self.timing_out:
            raise httpx2.ReadTimeout("simulated", request=request)
        if self.status != 200:
            return httpx2.Response(self.status, json=OPENAI_ERROR_BODY)
        return httpx2.Response(200, json=self.body)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))


def converse_response(text: str, *, stop_reason: str = "end_turn", cached_tokens: int = 0) -> dict:
    """A Bedrock Converse response, as the API returns it."""
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "metrics": {"latencyMs": 1},
        # Converse reports cached tokens apart from inputTokens: 12 input tokens in total.
        "usage": {
            "inputTokens": 12 - cached_tokens,
            "outputTokens": 5,
            "totalTokens": 17,
            "cacheReadInputTokens": cached_tokens,
        },
    }


class _Body(BytesIO):
    """A response body as botocore reads it."""

    def stream(self, **_kwargs):
        yield self.read()


@dataclass
class FakeBedrock:
    """The Bedrock endpoint: answers with `status` and `body`, or no response at all when
    `timing_out` is set. Keeps every request body, with the model its URL names."""

    status: int = 200
    body: dict = field(default_factory=lambda: converse_response('{"answer": 4}'))
    timing_out: bool = False
    requests: list[dict] = field(default_factory=list)

    def handle(self, request: AWSPreparedRequest, **_kwargs) -> AWSResponse:
        model = unquote(urlsplit(request.url).path.split("/")[2])
        self.requests.append({"model": model, **json.loads(request.body)})
        if self.timing_out:
            raise ReadTimeoutError(endpoint_url=request.url)
        body = self.body if self.status == 200 else {"message": "simulated"}
        return AWSResponse(request.url, self.status, {}, _Body(json.dumps(body).encode()))

    def client(self, settings: Settings) -> Any:
        """The real client, with its requests answered here instead of sent."""
        client = bedrock_client(settings)
        client.meta.events.register("before-send.bedrock-runtime.Converse", self.handle)
        return client


@dataclass(frozen=True)
class BilledFailure:
    """A scripted call that was billed and then failed, like an invalid structured output."""

    error: Exception


@dataclass(frozen=True)
class NoResponse:
    """A scripted call that got no response, like a timeout: usage unknown, model unavailable."""


@dataclass
class ScriptedAdapter:
    """A `ModelAdapter` that returns or raises the scripted outcomes in order.

    Each call waits `delay_s` first, so a node timeout can cancel it.
    """

    model: str
    outcomes: list[BaseModel | Exception | BilledFailure | NoResponse]
    prompts: list[Prompt] = field(default_factory=list)
    delay_s: float = 0

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        self.prompts.append(prompt)
        await asyncio.sleep(self.delay_s)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, NoResponse):
            record_usage(
                ModelUsage(
                    model=self.model, outcome="no_response", input_tokens=None, output_tokens=None
                )
            )
            raise ModelUnavailableError("simulated timeout")
        record_usage(ModelUsage(model=self.model, input_tokens=10, output_tokens=2))
        if isinstance(outcome, BilledFailure):
            raise outcome.error
        assert isinstance(outcome, schema)
        return outcome
