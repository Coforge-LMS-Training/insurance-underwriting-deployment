"""The model every agent uses: Claude in Foundry, falling back to OpenAI when Claude is
unavailable unless the fallback is turned off, and the fault injection wrapper when a fault
mode is set."""

import httpx2
from langchain_core.callbacks import BaseCallbackHandler

from underwriting.config import Settings
from underwriting.models.base import ModelAdapter
from underwriting.models.fallback import FallbackAdapter
from underwriting.models.faults import FaultInjectingAdapter
from underwriting.models.foundry import build_foundry_adapter
from underwriting.models.openai import build_openai_adapter
from underwriting.schemas import ScoringReasoning

# The failure demonstration faults one call: APP-002's risk scoring (PLAN.md Phase 5).
FAULT_CASE = "APP-002"
FAULT_TARGET = ScoringReasoning


def build_model_adapter(
    settings: Settings,
    *,
    case_id: str | None = None,
    http_client: httpx2.AsyncClient | None = None,
    openai_http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ModelAdapter:
    """The primary model with its fallback, or alone when `use_fallback` is off. With a fault
    mode set, the model for `FAULT_CASE` is wrapped once more, around both, so its risk
    scoring call times out and the fallback can't answer it."""
    primary = build_foundry_adapter(settings, http_client=http_client, callbacks=callbacks)
    adapter: ModelAdapter = primary
    if settings.use_fallback:
        adapter = FallbackAdapter(
            primary,
            build_openai_adapter(settings, http_client=openai_http_client, callbacks=callbacks),
        )
    if settings.fault_mode is None or case_id != FAULT_CASE:
        return adapter
    failures = settings.fault_failures if settings.fault_mode == "transient" else None
    return FaultInjectingAdapter(adapter, FAULT_TARGET, failures)
