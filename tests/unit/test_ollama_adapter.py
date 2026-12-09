"""The on-prem Ollama adapter: real Ollama client and LangChain, fake server."""

import json
from typing import Annotated

import httpx
import pytest
from pydantic import BaseModel, Field

from tests.fakes import error_from
from underwriting.config import Settings
from underwriting.errors import ModelRequestError, ModelUnavailableError, StructuredOutputError
from underwriting.models import ModelUsage, Prompt
from underwriting.models.ollama import build_ollama_adapter


class Note(BaseModel):
    # The pattern the contracts use for free text: at least one non-space character.
    text: Annotated[str, Field(pattern=r"\S")]


PROMPT = Prompt(system="Write a note.", user="Kitchen fire risk.")
SETTINGS = Settings()


def _reply(content: str, *, done_reason: str = "stop") -> httpx.Response:
    """One Ollama /api/chat answer, as the server sends the last line of a stream."""
    return httpx.Response(
        200,
        json={
            "model": "gemma3:12b",
            "created_at": "2026-12-08T00:00:00Z",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": done_reason,
            "prompt_eval_count": 120,
            "eval_count": 30,
        },
    )


ANSWER = json.dumps({"text": "Hood cleaned twice a year."})


class _FakeOllama:
    """Answers each request with the next scripted response, and keeps each request body."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


async def _generate(fake: _FakeOllama, usage: list[ModelUsage] | None = None) -> Note:
    adapter = build_ollama_adapter(SETTINGS, transport=httpx.MockTransport(fake.handle))
    sink = usage if usage is not None else []
    return await adapter.generate(Note, PROMPT, record_usage=sink.append)


# --- responses ------------------------------------------------------------------------


async def test_ollama_adapter_valid_answer_is_returned_as_the_schema():
    assert await _generate(_FakeOllama(_reply(ANSWER))) == Note(text="Hood cleaned twice a year.")


async def test_ollama_adapter_valid_answer_records_its_token_usage():
    usage: list[ModelUsage] = []

    await _generate(_FakeOllama(_reply(ANSWER)), usage)

    assert [(u.model, u.input_tokens, u.output_tokens) for u in usage] == [("gemma3:12b", 120, 30)]


async def test_ollama_adapter_cut_off_answer_raises_structured_output_error():
    fake = _FakeOllama(_reply('{"text": "Hood cle', done_reason="length"))

    assert isinstance(await error_from(_generate(fake)), StructuredOutputError)


async def test_ollama_adapter_answer_breaking_a_pattern_raises_structured_output_error():
    # The grammar no longer enforces patterns, so validating the answer must.
    fake = _FakeOllama(_reply(json.dumps({"text": "   "})))

    assert isinstance(await error_from(_generate(fake)), StructuredOutputError)


# --- the request ------------------------------------------------------------------------


async def test_ollama_adapter_schema_sent_to_ollama_has_no_patterns():
    fake = _FakeOllama(_reply(ANSWER))

    await _generate(fake)

    assert "pattern" not in json.dumps(fake.requests[0]["format"])


async def test_ollama_adapter_asks_for_no_thinking():
    fake = _FakeOllama(_reply(ANSWER))

    await _generate(fake)

    assert fake.requests[0]["think"] is False


async def test_ollama_adapter_uses_the_configured_model():
    fake = _FakeOllama(_reply(ANSWER))

    await _generate(fake)

    assert fake.requests[0]["model"] == "gemma3:12b"


# --- failures ---------------------------------------------------------------------------


async def test_ollama_adapter_unknown_model_raises_model_request_error():
    fake = _FakeOllama(httpx.Response(404, json={"error": "model 'gemma3:12b' not found"}))

    assert isinstance(await error_from(_generate(fake)), ModelRequestError)


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")],
    ids=["server_down", "timeout"],
)
async def test_ollama_adapter_no_response_raises_model_unavailable_error(error):
    assert isinstance(await error_from(_generate(_FakeOllama(error))), ModelUnavailableError)


async def test_ollama_adapter_failed_call_records_unknown_usage():
    usage: list[ModelUsage] = []

    await error_from(_generate(_FakeOllama(httpx.ConnectError("refused")), usage))

    assert [(u.outcome, u.input_tokens) for u in usage] == [("no_response", None)]
