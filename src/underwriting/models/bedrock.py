"""The default fallback model: GPT on Amazon Bedrock, through `langchain-aws`. AWS hosts it, so an
outage of Claude in Microsoft Foundry doesn't take the fallback down with it.

This is the only module that constructs `ChatBedrockConverse` or a Bedrock client.
"""

from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectionError, HTTPClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import BaseCallbackHandler

from underwriting.config import Settings
from underwriting.errors import ConfigurationError
from underwriting.models.chat import ChatModelAdapter, ProviderErrors

# Connecting is quick or it fails; the request timeout is for the answer.
CONNECT_TIMEOUT_S = 5
# Model timeout, model error, and throttled or not ready; a 5xx is a server error.
UNAVAILABLE_STATUSES = {408, 424, 429}


def is_outage(error: Exception) -> bool:
    """Whether Bedrock's error response means the model is unavailable.

    botocore raises one class, ClientError, for every error status, so the status decides.
    """
    if not isinstance(error, ClientError):
        return False
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
    return status >= 500 or status in UNAVAILABLE_STATUSES


# Any other BotoCoreError (such as an expired login) is raised before a request is sent.
BEDROCK_ERRORS = ProviderErrors(
    no_response=(HTTPClientError, ConnectionError),
    unavailable=(),
    rejected=(ClientError, BotoCoreError),
    is_outage=is_outage,
)


def bedrock_client(settings: Settings) -> Any:
    """A Bedrock client with the standard AWS credentials: the task role on ECS, the AWS
    profile or login locally. No model key exists to store."""
    try:
        session = boto3.Session(region_name=settings.aws_region)
        credentials = session.get_credentials()
    except BotoCoreError as error:
        raise ConfigurationError(f"AWS credentials for the fallback model: {error}") from error
    if credentials is None:
        raise ConfigurationError(
            "No AWS credentials for the Bedrock fallback model; log in to AWS, or set "
            "UNDERWRITING_USE_FALLBACK=false"
        )
    return session.client(
        "bedrock-runtime",
        config=Config(
            connect_timeout=CONNECT_TIMEOUT_S,
            read_timeout=settings.request_timeout_s,
            # LangGraph owns retries; SDK retries would multiply them.
            retries={"total_max_attempts": 1},
        ),
    )


def build_bedrock_adapter(
    settings: Settings,
    *,
    client: Any = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ChatModelAdapter:
    """The fallback model. `client` lets tests fake the network; `callbacks` (such as
    Langfuse's handler) see each model call."""
    chat_model = ChatBedrockConverse(
        model=settings.bedrock_model,
        client=client or bedrock_client(settings),
        region_name=settings.aws_region,
        max_tokens=settings.max_output_tokens,
        # GPT models on Bedrock follow the JSON schema exactly only when this is set.
        additional_model_request_fields={"text": {"format": {"strict": True}}},
        callbacks=callbacks,
    )
    return ChatModelAdapter(chat_model, settings.bedrock_model, BEDROCK_ERRORS, drop_patterns=True)
