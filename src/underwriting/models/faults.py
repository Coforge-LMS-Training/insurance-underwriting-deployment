"""Deliberate faults for the failure demonstration (PLAN.md Phase 5).

`FaultInjectingAdapter` wraps the whole model adapter, primary and fallback together, so the
fallback can't rescue an injected fault: the timeout is raised before any model is called.
"""

from dataclasses import dataclass

from pydantic import BaseModel

from underwriting.errors import InjectedTimeout
from underwriting.models.base import ModelAdapter, Prompt, UsageSink


@dataclass
class FaultInjectingAdapter:
    """Raises `InjectedTimeout` instead of calling `inner` for calls that produce `target`.

    The first `failures` such calls fail and later ones go through (a transient fault);
    with `failures=None` every one fails (a persistent fault). Other calls are untouched.
    Built per run, so each run starts with its full count of failures.
    """

    inner: ModelAdapter
    target: type[BaseModel]
    failures: int | None
    injected: int = 0

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        if schema is self.target and (self.failures is None or self.injected < self.failures):
            self.injected += 1
            raise InjectedTimeout(f"injected timeout {self.injected} on the {schema.__name__} call")
        return await self.inner.generate(schema, prompt, record_usage=record_usage)
