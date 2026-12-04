"""The primary model: Claude in Microsoft Foundry, through `langchain-anthropic`.

This is the only module that constructs `ChatAnthropic` or imports the Anthropic SDK.
"""

import anthropic
import httpx2
from anthropic import AnthropicFoundry, AsyncAnthropicFoundry
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler

from underwriting.config import Settings
from underwriting.models.chat import ChatModelAdapter, ProviderErrors

# langchain-anthropic re-raises SDK errors as subclasses, so the SDK classes match.
# Overloaded (529) and 503 are InternalServerErrors.
ANTHROPIC_ERRORS = ProviderErrors(
    no_response=anthropic.APIConnectionError,
    unavailable=(anthropic.RateLimitError, anthropic.InternalServerError),
    rejected=anthropic.APIStatusError,
)


def build_foundry_adapter(
    settings: Settings,
    *,
    http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ChatModelAdapter:
    """The primary deployment. `http_client` lets tests fake the network; `callbacks` (such
    as Langfuse's handler) see each model call."""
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
        model_name=settings.model,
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
    return ChatModelAdapter(chat_model, settings.model, ANTHROPIC_ERRORS)
