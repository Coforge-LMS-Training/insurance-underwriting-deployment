"""The model port: the only model interface agents see.

Agents depend on `ModelAdapter`, `Prompt` and `ModelUsage`, never on LangChain or a provider
SDK, so a provider can be swapped (or faked in tests) without touching any agent.
"""

from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class Prompt(BaseModel):
    """System instructions and the user turn. Untrusted data goes in delimited blocks in `user`."""

    model_config = ConfigDict(frozen=True)

    system: str
    user: str


class ModelUsage(BaseModel):
    """Token usage of one model call, named by the model (deployment) that answered it.

    `input_tokens` includes any cache tokens, which are also reported separately; prompt
    caching is disabled, so both cache counts are expected to be zero.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


UsageSink = Callable[[ModelUsage], None]


class ModelAdapter(Protocol):
    """Generates a validated `schema` instance from a prompt.

    Implementations translate provider errors into the pipeline's own types:
    `ModelUnavailableError` (retried), `StructuredOutputError` (retried) and
    `ModelRequestError` (never retried). Usage is reported through `record_usage` before
    any output error is raised, because an invalid response is still billed.
    """

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T: ...
