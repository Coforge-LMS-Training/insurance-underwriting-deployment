"""The fallback model, on OpenAI through `langchain-openai`: a different provider, so an
outage of Claude in Foundry doesn't take the fallback down with it.

This is the only module that constructs `ChatOpenAI` or imports the OpenAI SDK.
"""

import httpx2
import openai
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from underwriting.config import Settings
from underwriting.models.chat import ChatModelAdapter, ProviderErrors

OPENAI_ENDPOINT = "https://api.openai.com/v1"
# APITimeoutError is an APIConnectionError.
OPENAI_ERRORS = ProviderErrors(
    no_response=openai.APIConnectionError,
    unavailable=(openai.RateLimitError, openai.InternalServerError),
    rejected=openai.APIStatusError,
)


def build_openai_adapter(
    settings: Settings,
    *,
    http_client: httpx2.AsyncClient | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ChatModelAdapter:
    """The fallback model. `http_client` lets tests fake the network; `callbacks` (such as
    Langfuse's handler) see each model call."""
    chat_model = ChatOpenAI(
        model=settings.fallback_model,
        api_key=SecretStr(settings.require_openai_api_key()),
        # Always pass the endpoint: given None, the SDK reads OPENAI_BASE_URL itself.
        base_url=OPENAI_ENDPOINT,
        # LangGraph owns retries; SDK retries would multiply them.
        max_retries=0,
        timeout=settings.request_timeout_s,
        max_completion_tokens=settings.max_output_tokens,
        http_async_client=http_client,
        # The Responses API reports a cut-off answer as a finish reason; Chat Completions
        # with a response format has the SDK raise instead, before usage is read.
        use_responses_api=True,
        # Applications hold business details: OpenAI keeps no copy of the response.
        store=False,
        callbacks=callbacks,
    )
    return ChatModelAdapter(chat_model, settings.fallback_model, OPENAI_ERRORS, schema_as_json=True)
