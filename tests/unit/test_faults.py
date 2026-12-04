"""Fault injection: a deliberate timeout on one kind of model call, for the failure demo."""

import pytest
from pydantic import BaseModel

from tests.fakes import ScriptedAdapter, error_from
from underwriting.errors import InjectedTimeout
from underwriting.models import ModelUsage, Prompt
from underwriting.models.faults import FaultInjectingAdapter


class Target(BaseModel):
    """The output of the call that fails (risk scoring's, in the demonstration)."""

    value: int


class Other(BaseModel):
    """The output of any other call, which is never faulted."""

    value: int


PROMPT = Prompt(system="system", user="user")
ANSWER = Target(value=1)


def _inner(*outcomes: BaseModel) -> ScriptedAdapter:
    return ScriptedAdapter("opus", list(outcomes))


async def _call(adapter: FaultInjectingAdapter, schema: type[BaseModel] = Target) -> BaseModel:
    return await adapter.generate(schema, PROMPT, record_usage=lambda _: None)


async def _call_n_times(adapter: FaultInjectingAdapter, n: int) -> None:
    for _ in range(n):
        await error_from(_call(adapter))


# Transient: the first `failures` target calls fail, then the call goes through


async def test_fault_injecting_adapter_transient_first_call_raises_injected_timeout():
    adapter = FaultInjectingAdapter(_inner(ANSWER), Target, failures=2)

    with pytest.raises(InjectedTimeout):
        await _call(adapter)


async def test_fault_injecting_adapter_transient_call_after_its_failures_returns_the_answer():
    adapter = FaultInjectingAdapter(_inner(ANSWER), Target, failures=2)
    await _call_n_times(adapter, 2)

    result = await _call(adapter)

    assert result == ANSWER


# Persistent: every target call fails


async def test_fault_injecting_adapter_persistent_fails_every_target_call():
    adapter = FaultInjectingAdapter(_inner(ANSWER), Target, failures=None)
    await _call_n_times(adapter, 3)

    with pytest.raises(InjectedTimeout):
        await _call(adapter)


# Scope: only the target call is faulted, and nothing reaches the model


async def test_fault_injecting_adapter_other_call_reaches_the_model():
    answer = Other(value=2)
    adapter = FaultInjectingAdapter(_inner(answer), Target, failures=None)

    result = await _call(adapter, Other)

    assert result == answer


async def test_fault_injecting_adapter_other_call_does_not_use_up_a_failure():
    adapter = FaultInjectingAdapter(_inner(Other(value=2), ANSWER), Target, failures=1)
    await _call(adapter, Other)

    with pytest.raises(InjectedTimeout):
        await _call(adapter)


async def test_fault_injecting_adapter_injected_fault_never_calls_the_wrapped_model():
    # The wrapped model includes the fallback, so the fallback can't rescue the fault.
    inner = _inner(ANSWER)
    adapter = FaultInjectingAdapter(inner, Target, failures=None)

    await error_from(_call(adapter))

    assert inner.prompts == []


async def test_fault_injecting_adapter_injected_fault_records_no_model_call():
    usage: list[ModelUsage] = []
    adapter = FaultInjectingAdapter(_inner(ANSWER), Target, failures=None)

    await error_from(adapter.generate(Target, PROMPT, record_usage=usage.append))

    assert usage == []
