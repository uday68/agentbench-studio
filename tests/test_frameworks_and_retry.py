"""Tests for LangChain, CrewAI, AutoGen adapters and retry/fallback fault handling."""

from agentbench.frameworks import ADAPTER_REGISTRY, ResilientExecutor
from agentbench.models import AgentTask
from agentbench.providers import BaseLLMProvider, ModelResponse, TransientProviderError, build_provider


class AlwaysFailProvider(BaseLLMProvider):
    name = "failing_openai"
    model_name = "gpt-4o-mini"

    def generate(self, prompt: str, expected_hint: str | None = None, step: int = 0) -> ModelResponse:
        raise TransientProviderError("Simulated HTTP 429")


class FlakyThenSuccessProvider(BaseLLMProvider):
    name = "flaky_openai"
    model_name = "gpt-4o-mini"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str, expected_hint: str | None = None, step: int = 0) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            raise TransientProviderError("Transient 503")
        return ModelResponse(expected_hint or "ok", 40, 20, 95.0, 0.0001, self.name, self.model_name)


def test_all_three_frameworks_execute_multi_step_task():
    task = AgentTask(
        task_id="t-001",
        category="multi_step_tool",
        prompt="Compute 15 * 3 + 7",
        expected_answer="52",
        required_tools=["calculator"],
        metadata={"expression": "15 * 3 + 7"},
    )
    provider = build_provider("openai")
    executor = ResilientExecutor()
    for fw_name, adapter_cls in ADAPTER_REGISTRY.items():
        res = executor.execute(adapter_cls(), task, provider)
        assert res.framework == fw_name
        assert len(res.steps) == 2
        assert res.steps[0].tool_call is not None
        assert res.steps[0].tool_call.output == {"result": "52"}


def test_resilient_executor_retries_and_recovers():
    task = AgentTask(
        task_id="t-retry",
        category="extraction",
        prompt="Extract q3_churn_rate",
        expected_answer="14.2%",
        required_tools=["dataset_lookup"],
        metadata={"metric_key": "q3_churn_rate"},
    )
    res = ResilientExecutor(max_retries=2, backoff_base_sec=0.001).execute(
        ADAPTER_REGISTRY["langchain"](),
        task,
        FlakyThenSuccessProvider(),
    )
    assert res.retries_used == 1
    assert res.fallback_triggered is False
    assert res.is_correct is True


def test_resilient_executor_fails_over_to_fallback_provider():
    task = AgentTask(
        task_id="t-fallback",
        category="multi_step_tool",
        prompt="Compute 10 * 2 + 7",
        expected_answer="27",
        required_tools=["calculator"],
        metadata={"expression": "10 * 2 + 7"},
    )
    res = ResilientExecutor(max_retries=1, backoff_base_sec=0.001).execute(
        ADAPTER_REGISTRY["crewai"](),
        task,
        AlwaysFailProvider(),
        fallback_provider=build_provider("huggingface"),
    )
    assert res.retries_used == 1
    assert res.fallback_triggered is True
    assert res.provider == "huggingface"
