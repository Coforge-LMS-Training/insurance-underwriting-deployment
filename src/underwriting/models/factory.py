"""The model every agent uses: Claude in Foundry, falling back to GPT on Amazon Bedrock
(or on OpenAI) when Claude is unavailable unless the fallback is turned off, or a local Ollama
model on its own; and the fault injection wrapper when a fault mode is set."""

from typing import Any

import httpx2
from langchain_core.callbacks import BaseCallbackHandler

from underwriting.config import Settings
from underwriting.models.base import ModelAdapter
from underwriting.models.bedrock import build_bedrock_adapter
from underwriting.models.fallback import FallbackAdapter
from underwriting.models.faults import FaultInjectingAdapter
from underwriting.models.foundry import build_foundry_adapter
from underwriting.models.ollama import build_ollama_adapter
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
    bedrock_client: Any = None,
    openai_http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ModelAdapter:
    """The primary model with its fallback, or alone when `use_fallback` is off; with the
    ollama provider, the local model alone. With a fault mode set, the model for `FAULT_CASE`
    is wrapped once more, around both, so its risk scoring call times out and the fallback
    can't answer it."""
    adapter: ModelAdapter
    if settings.provider == "ollama":
        # On-prem: nothing leaves the machine, so there is no cloud fallback.
        adapter = build_ollama_adapter(settings, callbacks=callbacks)
    elif settings.use_fallback:
        primary = build_foundry_adapter(settings, http_client=http_client, callbacks=callbacks)
        if settings.fallback_provider == "bedrock":
            fallback = build_bedrock_adapter(settings, client=bedrock_client, callbacks=callbacks)
        else:
            fallback = build_openai_adapter(
                settings, http_client=openai_http_client, callbacks=callbacks
            )
        adapter = FallbackAdapter(primary, fallback)
    else:
        adapter = build_foundry_adapter(settings, http_client=http_client, callbacks=callbacks)
    if settings.fault_mode is None or case_id != FAULT_CASE:
        return adapter
    failures = settings.fault_failures if settings.fault_mode == "transient" else None
    return FaultInjectingAdapter(adapter, FAULT_TARGET, failures)
