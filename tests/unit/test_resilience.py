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
        _Model.model_validate({"value": "not a number"})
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
    ids=["injected_timeout", "structured_output", "model_unavailable", "node_timeout"],
)
def test_is_retryable_operational_failure_is_true(error):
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
    ids=[
        "plain_value_error",
        "builtin_timeout",
        "configuration",
        "model_request",
        "pydantic_validation",
        "key_error",
    ],
)
def test_is_retryable_other_error_is_false(error):
    assert not is_retryable(error)


def test_retry_policy_max_attempts_is_3():
    assert build_retry_policy().max_attempts == 3


def test_retry_policy_initial_interval_is_1_second():
    assert build_retry_policy().initial_interval == 1.0


def test_retry_policy_jitter_is_enabled():
    assert build_retry_policy().jitter is True


def test_retry_policy_retry_on_is_the_is_retryable_predicate():
    assert build_retry_policy().retry_on is is_retryable
