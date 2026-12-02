import pytest
from langgraph.errors import NodeTimeoutError
from pydantic import BaseModel, ValidationError

from underwriting.resilience import (
    ConfigurationError,
    InjectedTimeout,
    ModelRequestError,
    ModelUnavailableError,
    StructuredOutputError,
    build_retry_policy,
    is_retryable,
)


class _Model(BaseModel):
    value: int


def _validation_error() -> ValidationError:
    try:
        _Model(value="not a number")
    except ValidationError as error:
        return error
    raise AssertionError("expected a ValidationError")


@pytest.mark.parametrize(
    "error",
    [
        InjectedTimeout("simulated"),
        StructuredOutputError("bad output"),
        ModelUnavailableError("529 overloaded"),
        NodeTimeoutError("risk_scoring", 61.0, kind="run", run_timeout=60.0),
    ],
)
def test_operational_failures_are_retried(error):
    assert is_retryable(error)


@pytest.mark.parametrize(
    "error",
    [
        ValueError("plain value error"),
        TimeoutError("built-in timeout"),
        ConfigurationError("missing key"),
        ModelRequestError("401 bad key"),
        _validation_error(),
        KeyError("bug"),
    ],
)
def test_other_errors_are_not_retried(error):
    assert not is_retryable(error)


def test_retry_policy_matches_the_plan():
    policy = build_retry_policy()

    assert policy.max_attempts == 3
    assert policy.initial_interval == 1.0
    assert policy.jitter is True
    assert policy.retry_on is is_retryable
