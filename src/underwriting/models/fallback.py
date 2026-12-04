"""Primary model first; the fallback model only when the primary is unavailable."""

from dataclasses import dataclass

from pydantic import BaseModel

from underwriting.errors import ModelUnavailableError
from underwriting.models.base import ModelAdapter, Prompt, UsageSink


@dataclass(frozen=True)
class FallbackAdapter:
    """Calls `fallback` only when `primary` raises `ModelUnavailableError`.

    Invalid output is retried on the primary by LangGraph, and a rejected request (a bad key
    or model) must surface rather than be hidden. Each call records its own usage.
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
