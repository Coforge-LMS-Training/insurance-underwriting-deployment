"""The on-prem model: a local model served by Ollama, through `langchain-ollama`.

Nothing leaves the machine, so there is no fallback to a cloud provider. This is the only
module that constructs `ChatOllama` or imports the Ollama client.
"""

from typing import Any

import httpx
import ollama
from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama

from underwriting.config import Settings
from underwriting.models.chat import ChatModelAdapter, ProviderErrors

# The Ollama client is built on httpx: a timeout or refused connection is a TransportError.
# The server answers every other failure (an unknown model, an invalid request) with
# ResponseError, which retrying won't fix.
OLLAMA_ERRORS = ProviderErrors(
    no_response=httpx.TransportError,
    unavailable=(),
    rejected=ollama.ResponseError,
)


def build_ollama_adapter(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ChatModelAdapter:
    """The local model. `transport` lets tests fake the Ollama server; `callbacks` see each
    model call."""
    async_client: dict[str, Any] = {"transport": transport} if transport else {}
    chat_model = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        num_predict=settings.max_output_tokens,
        client_kwargs={"timeout": settings.request_timeout_s},
        async_client_kwargs=async_client,
        # Thinking is off: the answer must be the JSON object alone, and a long chain of
        # thought on a laptop would outlast the request timeout.
        reasoning=False,
        callbacks=callbacks,
    )
    return ChatModelAdapter(
        chat_model,
        settings.ollama_model,
        OLLAMA_ERRORS,
        finish_reason_key="done_reason",
        drop_patterns=True,
    )
