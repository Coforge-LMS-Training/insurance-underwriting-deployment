"""Claude in Microsoft Foundry, through `langchain-anthropic`.

This is the only module that constructs `ChatAnthropic` or imports the Anthropic SDK.
Using another provider means another adapter like `FoundryAdapter` and a change to
`build_model_adapter`; agents only ever see `ModelAdapter`.
"""

from dataclasses import dataclass
from typing import Any, Literal, cast

import anthropic
import httpx2
from anthropic import AnthropicFoundry, AsyncAnthropicFoundry
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, ValidationError

from underwriting.config import Settings
from underwriting.errors import (
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
)
from underwriting.models.base import ModelAdapter, ModelUsage, Prompt, UsageSink
from underwriting.models.fallback import FallbackAdapter
from underwriting.models.faults import FaultInjectingAdapter
from underwriting.schemas import ScoringReasoning

# The failure demonstration faults one call: APP-002's risk scoring (PLAN.md Phase 5).
FAULT_CASE = "APP-002"
FAULT_TARGET = ScoringReasoning


@dataclass(frozen=True)
class FoundryAdapter:
    """A `ModelAdapter` for one Foundry deployment."""

    chat_model: ChatAnthropic
    deployment: str

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        """Call the model with structured outputs and return a validated `schema` instance.

        Tracing callbacks are attached to the chat model when it is built, so only the model
        call is traced, not each LangChain step that parses its output.
        """
        structured = self.chat_model.with_structured_output(
            schema, method="json_schema", include_raw=True
        )
        messages = [SystemMessage(prompt.system), HumanMessage(prompt.user)]
        try:
            # include_raw=True always returns {"raw", "parsed", "parsing_error"}.
            result = cast(dict[str, Any], await structured.ainvoke(messages))
        # langchain-anthropic re-raises SDK errors as subclasses, so the SDK classes match.
        # Every call is recorded. A failed one reports no usage, and whether it was billed isn't
        # assumed, so its cost is unknown rather than zero.
        except anthropic.APIConnectionError as error:
            # A timeout or dropped connection.
            record_usage(self._unreported("no_response"))
            raise ModelUnavailableError(f"{type(error).__name__}: {error}") from error
        # Overloaded (529) and 503 are InternalServerErrors.
        except (anthropic.RateLimitError, anthropic.InternalServerError) as error:
            record_usage(self._unreported("error_response"))
            raise ModelUnavailableError(f"{type(error).__name__}: {error}") from error
        except anthropic.APIStatusError as error:
            record_usage(self._unreported("error_response"))
            # Authentication, permission, unknown deployment, invalid request: retrying won't help.
            raise ModelRequestError(
                f"{type(error).__name__} ({error.status_code}): {error}"
            ) from error

        raw = result["raw"]
        if not isinstance(raw, AIMessage) or raw.usage_metadata is None:
            raise StructuredOutputError(f"{self.deployment} returned a response without usage")
        record_usage(self._usage(raw.usage_metadata))

        # LangChain's parser repairs truncated JSON, so its "parsed" result isn't used: a
        # cut-off answer must fail and be retried, not pass with its missing parts dropped.
        stop_reason = raw.response_metadata.get("stop_reason")
        if stop_reason != "end_turn":
            raise StructuredOutputError(
                f"{self.deployment} did not finish its answer (stop_reason={stop_reason})"
            )
        try:
            return schema.model_validate_json(raw.text)
        except ValidationError as error:
            raise StructuredOutputError(
                f"{self.deployment} response did not match {schema.__name__} "
                f"(stop_reason={stop_reason}): {error}"
            ) from error

    def _unreported(self, outcome: Literal["error_response", "no_response"]) -> ModelUsage:
        return ModelUsage(
            model=self.deployment, outcome=outcome, input_tokens=None, output_tokens=None
        )

    def _usage(self, metadata: UsageMetadata) -> ModelUsage:
        details = metadata.get("input_token_details", {})
        return ModelUsage(
            model=self.deployment,
            input_tokens=metadata["input_tokens"],
            output_tokens=metadata["output_tokens"],
            cache_read_tokens=details.get("cache_read") or 0,
            cache_creation_tokens=details.get("cache_creation") or 0,
        )


def build_foundry_adapter(
    settings: Settings,
    deployment: str,
    *,
    http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> FoundryAdapter:
    """Build an adapter for one Foundry deployment. `http_client` lets tests fake the network;
    `callbacks` (such as Langfuse's handler) see each model call."""
    client_args = {
        "api_key": settings.require_api_key(),
        # Always pass the full endpoint: given None, the SDK falls back to reading
        # ANTHROPIC_FOUNDRY_* variables itself, bypassing Settings.
        "base_url": settings.foundry_endpoint,
        # LangGraph owns retries; SDK retries would multiply them.
        "max_retries": 0,
        "timeout": settings.request_timeout_s,
    }
    # Arguments use ChatAnthropic's field aliases, the names type checkers accept;
    # they also don't see the defaults of `timeout` and `stop`, so both are passed.
    chat_model = ChatAnthropic(
        model_name=deployment,
        async_client=AsyncAnthropicFoundry(**client_args, http_client=http_client),
        # Also set the sync client, so an accidental sync call can never send the
        # Foundry key to the default Anthropic endpoint.
        client=AnthropicFoundry(**client_args),
        max_tokens_to_sample=settings.max_output_tokens,
        output_config={"effort": settings.effort},
        timeout=settings.request_timeout_s,
        stop=None,
        max_retries=0,
        callbacks=callbacks,
    )
    return FoundryAdapter(chat_model, deployment)


def build_model_adapter(
    settings: Settings,
    *,
    case_id: str | None = None,
    http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ModelAdapter:
    """The primary deployment, wrapped with the fallback deployment when one is configured.

    With a fault mode set, the model for `FAULT_CASE` is wrapped once more, around both
    deployments, so its risk scoring call times out and the fallback can't answer it.
    """
    adapter: ModelAdapter = build_foundry_adapter(
        settings, settings.model, http_client=http_client, callbacks=callbacks
    )
    if settings.fallback_model is not None:
        fallback = build_foundry_adapter(
            settings, settings.fallback_model, http_client=http_client, callbacks=callbacks
        )
        adapter = FallbackAdapter(adapter, fallback)
    if settings.fault_mode is None or case_id != FAULT_CASE:
        return adapter
    failures = settings.fault_failures if settings.fault_mode == "transient" else None
    return FaultInjectingAdapter(adapter, FAULT_TARGET, failures)
