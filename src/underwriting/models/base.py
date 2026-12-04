"""The model port: the only model interface agents see.

Agents depend on `ModelAdapter`, `Prompt` and `ModelUsage`, never on LangChain or a provider
SDK, so a provider can be swapped (or faked in tests) without touching any agent.
"""

from collections.abc import Callable
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

type TokenCount = Annotated[int, Field(ge=0)]


class Prompt(BaseModel):
    """System instructions and the user turn. Untrusted data goes in delimited blocks in `user`."""

    model_config = ConfigDict(frozen=True)

    system: str
    user: str


class ModelUsage(BaseModel):
    """One model call: the model (deployment) it was sent to, its outcome and its tokens.

    `input_tokens` includes any cache tokens, which are also reported separately. Prompt
    caching is disabled for Claude; OpenAI caches long prompts on its own, so the fallback
    may report cache reads. Both token counts are None when no usage came back: always for an
    error response or no response at all, and for a response that reported none. Each may
    still have been billed, so the call's cost is unknown, not zero.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    # A default, so attempt records written before outcomes were recorded still load.
    outcome: Literal["response", "error_response", "no_response"] = "response"
    input_tokens: TokenCount | None
    output_tokens: TokenCount | None
    cache_read_tokens: TokenCount = 0
    cache_creation_tokens: TokenCount = 0

    @model_validator(mode="after")
    def _counts_match_outcome(self) -> Self:
        if (self.input_tokens is None) != (self.output_tokens is None):
            raise ValueError("input_tokens and output_tokens are reported together or not at all")
        if self.outcome != "response" and self.reported:
            raise ValueError(f"a call with outcome {self.outcome} has no reported tokens")
        # Cache tokens are part of the input; more of them than input can't be priced.
        if self.cache_read_tokens + self.cache_creation_tokens > (self.input_tokens or 0):
            raise ValueError("cache tokens can't exceed the input tokens they are part of")
        return self

    @property
    def reported(self) -> bool:
        return self.input_tokens is not None


UsageSink = Callable[[ModelUsage], None]


class ModelAdapter(Protocol):
    """Generates a validated `schema` instance from a prompt.

    Implementations translate provider errors into the pipeline's own types:
    `ModelUnavailableError` (retried), `StructuredOutputError` (retried) and
    `ModelRequestError` (never retried). Usage is reported through `record_usage` before
    any output error is raised, because an invalid response is still billed; a call that
    failed with an error response or got no response is reported with unknown usage.
    """

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T: ...
