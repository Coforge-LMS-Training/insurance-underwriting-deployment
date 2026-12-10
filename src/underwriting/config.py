"""Runtime configuration, read from environment variables.

This module has no side effects: entry points (CLI, scripts) load `.env` themselves.
"""

import os
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from underwriting.errors import MAX_ATTEMPTS, ConfigurationError

Effort = Literal["low", "medium", "high", "xhigh", "max"]
Provider = Literal["foundry", "ollama"]
FallbackProvider = Literal["bedrock", "openai"]
FaultMode = Literal["transient", "persistent"]


class Settings(BaseModel):
    # Validation errors leave out the input values, so a configuration error never shows
    # a key; SecretStr masks keys in repr and logs. The require_* methods unwrap them for
    # the SDKs.
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    foundry_api_key: SecretStr | None = None
    foundry_resource: str | None = None
    foundry_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    # On Microsoft Foundry the `model` parameter is the deployment name.
    model: str = "claude-opus-5"
    # Off, only Claude is built and the fallback's credentials aren't needed (live CI). On,
    # missing credentials are a configuration error, not a quietly absent fallback.
    use_fallback: bool = True
    # Who answers when the primary is unavailable.
    fallback_provider: FallbackProvider = "bedrock"
    # A GPT model on Amazon Bedrock, named by its inference profile: "us." keeps requests in
    # US regions.
    bedrock_model: str = "us.openai.gpt-6.2-sol"
    aws_region: str = "us-east-1"
    # The OpenAI model, with the openai fallback. OpenAI shuts gpt-4o down in its API on
    # 14 Jan 2027; UNDERWRITING_FALLBACK_MODEL names its replacement.
    fallback_model: str = "gpt-4o"
    # ollama runs every call on a local model, with no fallback and no cloud credentials.
    provider: Provider = "foundry"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:12b"
    effort: Effort = "medium"
    max_output_tokens: int = Field(default=16_000, gt=0)
    request_timeout_s: float = Field(default=45.0, gt=0)
    node_timeout_s: float = Field(default=100.0, gt=0)
    # Fault injection for the failure demonstration: None in normal runs.
    fault_mode: FaultMode | None = None
    # How many risk scoring calls a transient fault fails before one succeeds.
    fault_failures: int = Field(default=2, gt=0)

    @model_validator(mode="after")
    def _requests_fit_inside_node_timeout(self) -> Self:
        # A primary request that times out, then the fallback request, must both finish
        # before LangGraph cancels the node; otherwise the fallback could never answer.
        if 2 * self.request_timeout_s >= self.node_timeout_s:
            raise ValueError("2 x request_timeout_s must be lower than node_timeout_s")
        return self

    @model_validator(mode="after")
    def _transient_fault_leaves_an_attempt(self) -> Self:
        # A transient fault that fails every attempt would escalate like a persistent one,
        # while the CLI says the call goes through.
        if self.fault_mode == "transient" and self.fault_failures >= MAX_ATTEMPTS:
            raise ValueError(
                f"fault_failures must be lower than the {MAX_ATTEMPTS} attempts per stage"
            )
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Self:
        env = os.environ if env is None else env
        mapping = {
            "foundry_api_key": "ANTHROPIC_FOUNDRY_API_KEY",
            "foundry_resource": "ANTHROPIC_FOUNDRY_RESOURCE",
            "foundry_base_url": "ANTHROPIC_FOUNDRY_BASE_URL",
            "openai_api_key": "OPENAI_API_KEY",
            "model": "UNDERWRITING_MODEL",
            "use_fallback": "UNDERWRITING_USE_FALLBACK",
            "fallback_provider": "UNDERWRITING_FALLBACK_PROVIDER",
            "bedrock_model": "BEDROCK_MODEL",
            "aws_region": "AWS_REGION",
            "fallback_model": "UNDERWRITING_FALLBACK_MODEL",
            "provider": "UNDERWRITING_PROVIDER",
            "ollama_base_url": "OLLAMA_BASE_URL",
            "ollama_model": "OLLAMA_MODEL",
            "effort": "UNDERWRITING_EFFORT",
            "max_output_tokens": "UNDERWRITING_MAX_OUTPUT_TOKENS",
            "request_timeout_s": "UNDERWRITING_REQUEST_TIMEOUT_S",
            "node_timeout_s": "UNDERWRITING_NODE_TIMEOUT_S",
            "fault_mode": "UNDERWRITING_FAULT_MODE",
            "fault_failures": "UNDERWRITING_FAULT_FAILURES",
        }
        values = {field: env[var] for field, var in mapping.items() if env.get(var)}
        try:
            # Environment values are strings; model_validate converts them to the field types.
            return cls.model_validate(values)
        except ValidationError as error:
            raise ConfigurationError(f"Invalid configuration: {error}") from error

    @property
    def foundry_endpoint(self) -> str:
        """The Foundry base URL, from whichever of resource or base URL is set."""
        self.require_foundry_credentials()
        if self.foundry_base_url:
            return self.foundry_base_url
        return f"https://{self.foundry_resource}.services.ai.azure.com/anthropic/"

    def require_api_key(self) -> str:
        """The API key in clear text, for the SDK client only."""
        key = self.foundry_api_key.get_secret_value() if self.foundry_api_key else ""
        if not key:
            raise ConfigurationError("ANTHROPIC_FOUNDRY_API_KEY is not set")
        return key

    def require_openai_api_key(self) -> str:
        """The OpenAI API key in clear text, for the SDK client only."""
        key = self.openai_api_key.get_secret_value() if self.openai_api_key else ""
        if not key:
            raise ConfigurationError("OPENAI_API_KEY is not set")
        return key

    def require_foundry_credentials(self) -> None:
        self.require_api_key()
        if bool(self.foundry_resource) == bool(self.foundry_base_url):
            raise ConfigurationError(
                "Set exactly one of ANTHROPIC_FOUNDRY_RESOURCE or ANTHROPIC_FOUNDRY_BASE_URL"
            )
