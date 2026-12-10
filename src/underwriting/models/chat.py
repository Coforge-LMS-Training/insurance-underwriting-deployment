"""A `ModelAdapter` around any LangChain chat model; each provider supplies its error classes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_json_schema
from pydantic import BaseModel, ValidationError

from underwriting.errors import ModelRequestError, ModelUnavailableError, StructuredOutputError
from underwriting.models.base import ModelUsage, Prompt, UsageSink


@dataclass(frozen=True)
class ProviderErrors:
    """A provider SDK's exception classes, grouped by what each means for the pipeline."""

    # A timeout or dropped connection.
    no_response: type[Exception] | tuple[type[Exception], ...]
    # Rate limited, overloaded or a server error: worth retrying, or the fallback.
    unavailable: tuple[type[Exception], ...]
    # Any other error status (authentication, unknown model, invalid request): retrying
    # won't help.
    rejected: type[Exception] | tuple[type[Exception], ...]
    # For an SDK that raises one class for every error status: whether this `rejected` error
    # is really an outage.
    is_outage: Callable[[Exception], bool] = lambda _: False
    # A response that reports a failure in its body, which LangChain raises as a ValueError:
    # whether it means the model is unavailable or the request was rejected, or None when
    # the ValueError isn't such a response.
    failed_response: Callable[[ValueError], Literal["unavailable", "rejected"] | None] = lambda _: (
        None
    )


@dataclass(frozen=True)
class ChatModelAdapter:
    """Calls one model with structured outputs and returns a validated `schema` instance.

    Tracing callbacks are attached to the chat model when it is built, so only the model
    call is traced, not each LangChain step that parses its output.
    """

    chat_model: BaseChatModel
    model: str
    errors: ProviderErrors
    # langchain-openai has the OpenAI SDK validate a Pydantic class itself, which raises on
    # invalid output before its usage is read; given the class's strict JSON schema instead,
    # it returns the response for the checks below.
    schema_as_json: bool = False
    # Where the response says why the model stopped; LangChain normalizes it for Anthropic,
    # OpenAI and Bedrock, while Ollama reports its own field. "stop" means the answer is complete.
    finish_reason_key: str = "normalized_finish_reason"
    # Ollama compiles the schema into a grammar that must match a `pattern` in full, so the
    # pattern \S ("contains a non-space character") would allow one character only. The
    # schema it gets has no patterns, nor does Bedrock's, whose grammar we can't inspect;
    # validating the answer below still enforces them.
    drop_patterns: bool = False

    async def generate[T: BaseModel](
        self, schema: type[T], prompt: Prompt, *, record_usage: UsageSink
    ) -> T:
        messages = [SystemMessage(prompt.system), HumanMessage(prompt.user)]
        try:
            # include_raw=True always returns {"raw", "parsed", "parsing_error"}.
            result = cast(dict[str, Any], await self._structured(schema).ainvoke(messages))
        # Every call is recorded. A failed one reports no usage, and whether it was billed
        # isn't assumed, so its cost is unknown rather than zero.
        except self.errors.no_response as error:
            record_usage(self._unreported("no_response"))
            raise ModelUnavailableError(f"{type(error).__name__}: {error}") from error
        except self.errors.unavailable as error:
            record_usage(self._unreported("error_response"))
            raise ModelUnavailableError(f"{type(error).__name__}: {error}") from error
        except self.errors.rejected as error:
            record_usage(self._unreported("error_response"))
            failed = ModelUnavailableError if self.errors.is_outage(error) else ModelRequestError
            raise failed(f"{type(error).__name__}: {error}") from error
        except ValueError as error:
            failure = self.errors.failed_response(error)
            if failure is None:
                raise
            record_usage(self._unreported("error_response"))
            failed = ModelUnavailableError if failure == "unavailable" else ModelRequestError
            raise failed(f"{self.model} reported a failure: {error}") from error

        raw = result["raw"]
        metadata = raw.usage_metadata if isinstance(raw, AIMessage) else None
        if metadata is None:
            # Billed like any response, so it is recorded, with its tokens unknown.
            record_usage(self._unreported("response"))
            raise StructuredOutputError(f"{self.model} returned a response without usage")
        record_usage(self._usage(metadata))

        # LangChain's parser repairs truncated JSON, so its "parsed" result isn't used: a
        # cut-off answer must fail and be retried, not pass with its missing parts dropped.
        finish = raw.response_metadata.get(self.finish_reason_key)
        if finish != "stop":
            raise StructuredOutputError(f"{self.model} did not finish its answer ({finish})")
        try:
            return schema.model_validate_json(raw.text)
        except ValidationError as error:
            raise StructuredOutputError(
                f"{self.model} response did not match {schema.__name__}: {error}"
            ) from error

    def _structured(self, schema: type[BaseModel]) -> Runnable:
        if self.drop_patterns:
            return self.chat_model.with_structured_output(
                _without_patterns(schema.model_json_schema()),
                method="json_schema",
                include_raw=True,
            )
        if self.schema_as_json:
            return self.chat_model.with_structured_output(
                convert_to_json_schema(schema, strict=True),
                method="json_schema",
                include_raw=True,
                strict=True,
            )
        return self.chat_model.with_structured_output(
            schema, method="json_schema", include_raw=True
        )

    def _unreported(
        self, outcome: Literal["response", "error_response", "no_response"]
    ) -> ModelUsage:
        return ModelUsage(model=self.model, outcome=outcome, input_tokens=None, output_tokens=None)

    def _usage(self, metadata: UsageMetadata) -> ModelUsage:
        details = metadata.get("input_token_details", {})
        return ModelUsage(
            model=self.model,
            input_tokens=metadata["input_tokens"],
            output_tokens=metadata["output_tokens"],
            cache_read_tokens=details.get("cache_read") or 0,
            cache_creation_tokens=details.get("cache_creation") or 0,
        )


def _without_patterns(node: Any) -> Any:
    """A JSON schema with every string `pattern` constraint removed."""
    if isinstance(node, dict):
        return {
            key: _without_patterns(value)
            for key, value in node.items()
            if not (key == "pattern" and isinstance(value, str))
        }
    if isinstance(node, list):
        return [_without_patterns(item) for item in node]
    return node
