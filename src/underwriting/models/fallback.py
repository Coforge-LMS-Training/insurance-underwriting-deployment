"""Primary model first; a fallback model only when the primary is unavailable."""

from dataclasses import dataclass

from pydantic import BaseModel

from underwriting.errors import ModelUnavailableError
from underwriting.models.base import ModelAdapter, Prompt, UsageSink


@dataclass(frozen=True)
class FallbackAdapter:
    """A `ModelAdapter` that calls `fallback` when `primary` raises `ModelUnavailableError`.

    Invalid output and rejected requests are not rescued: invalid output is retried on the
    primary by LangGraph, and a bad key or deployment must surface rather than be hidden.
    Each call reports its own usage, named by its model, so a primary call that timed out
    stays in the cost (as unknown) and the fallback's is priced at the fallback's rate.
    """

    primary: ModelAdapter
    fallback: ModelAdapter

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        try:
            return await self.primary.generate(schema, prompt, record_usage=record_usage)
        except ModelUnavailableError:
            return await self.fallback.generate(schema, prompt, record_usage=record_usage)
