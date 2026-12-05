"""Error types and the retry predicate shared by every LLM stage.

LangGraph's default `retry_on` does not retry `ValueError` or `OSError` subclasses, which
include Pydantic's `ValidationError` and the built-in `TimeoutError`. The pipeline therefore
uses its own error types and an explicit predicate instead of the default.
"""

from langgraph.errors import NodeTimeoutError
from langgraph.types import RetryPolicy


class RetryableStageError(Exception):
    """An operational failure in an LLM stage that is worth retrying."""


class InjectedTimeout(RetryableStageError):
    """A deliberate, simulated timeout raised by fault injection."""


class StructuredOutputError(RetryableStageError):
    """The model's response did not parse into the expected schema (or was a refusal)."""


class ModelUnavailableError(RetryableStageError):
    """The model didn't answer: timeout, connection error, rate limit or server error."""


class ConfigurationError(Exception):
    """Missing or invalid configuration. Never retried; surfaces as a technical failure."""


class ModelRequestError(Exception):
    """The provider rejected the request (bad key, unknown deployment, invalid request).

    Never retried and never sent to the fallback model; surfaces as a technical failure.
    """


def is_retryable(error: BaseException) -> bool:
    """True for operational failures: retried first, then escalated for human review.

    Provider errors count only once a model adapter has translated them, so this predicate
    doesn't depend on any provider SDK.
    """
    return isinstance(error, (RetryableStageError, NodeTimeoutError))


# Attempts per LLM stage, the first included.
MAX_ATTEMPTS = 3


def build_retry_policy(
    *, max_attempts: int = MAX_ATTEMPTS, initial_interval: float = 1.0, jitter: bool = True
) -> RetryPolicy:
    """3 attempts in total, exponential backoff with jitter, explicit predicate (PLAN.md §8).

    LangGraph's jitter adds up to a second per retry; tests turn it off to stay fast.
    """
    return RetryPolicy(
        initial_interval=initial_interval,
        backoff_factor=2.0,
        max_attempts=max_attempts,
        jitter=jitter,
        retry_on=is_retryable,
    )
