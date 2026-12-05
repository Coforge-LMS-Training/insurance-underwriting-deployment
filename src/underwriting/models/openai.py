"""The fallback model, on OpenAI through `langchain-openai`: a different provider, so an
outage of Claude in Foundry doesn't take the fallback down with it.

This is the only module that constructs `ChatOpenAI` or imports the OpenAI SDK.
"""

from typing import Literal

import httpx2
import openai
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from openai.types.responses import ResponseError
from pydantic import SecretStr

from underwriting.config import Settings
from underwriting.models.chat import ChatModelAdapter, ProviderErrors

OPENAI_ENDPOINT = "https://api.openai.com/v1"
# Failure codes a response can report that mean an outage, like a 429 or 5xx status.
UNAVAILABLE_CODES = {"server_error", "rate_limit_exceeded"}


def failed_response(error: ValueError) -> Literal["unavailable", "rejected"] | None:
    """What a Responses API failure means, from the response's own error code.

    langchain-openai raises a response that reports a failure (HTTP 200, status "failed")
    as ValueError(response.error); any other ValueError isn't one.
    """
    reported = error.args[0] if error.args else None
    if not isinstance(reported, ResponseError):
        return None
    return "unavailable" if reported.code in UNAVAILABLE_CODES else "rejected"


# APITimeoutError is an APIConnectionError.
OPENAI_ERRORS = ProviderErrors(
    no_response=openai.APIConnectionError,
    unavailable=(openai.RateLimitError, openai.InternalServerError),
    rejected=openai.APIStatusError,
    failed_response=failed_response,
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
