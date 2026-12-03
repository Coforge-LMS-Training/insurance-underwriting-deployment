"""Offline fakes: a fake Foundry endpoint behind the real SDK, and a scripted model adapter."""

import json
from collections.abc import Awaitable
from dataclasses import dataclass, field

import httpx2
from pydantic import BaseModel

from underwriting.models import ModelUsage, Prompt, UsageSink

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
    """Answers with `status` and `body`, except deployments listed in `failing` (status only).

    Keeps every request body, so tests can check what was sent and to which deployment.
    """

    status: int = 200
    body: dict = field(default_factory=lambda: messages_response('{"answer": 4}'))
    failing: dict[str, int] = field(default_factory=dict)
    requests: list[dict] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if body["model"] in self.failing:
            return httpx2.Response(self.failing[body["model"]], json=ERROR_BODY)
        return httpx2.Response(self.status, json=self.body)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))


@dataclass
class ScriptedAdapter:
    """A `ModelAdapter` that returns or raises the scripted outcomes in order."""

    model: str
    outcomes: list[BaseModel | Exception]
    prompts: list[Prompt] = field(default_factory=list)

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        self.prompts.append(prompt)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        record_usage(ModelUsage(model=self.model, input_tokens=10, output_tokens=2))
        assert isinstance(outcome, schema)
        return outcome
