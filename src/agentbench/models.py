"""Core data structures for tasks, tool calls, execution traces, and benchmark metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentTask:
    """Single evaluation or PoC task routed to an agent framework."""

    task_id: str
    category: str  # "reasoning" | "extraction" | "multi_step_tool"
    prompt: str
    expected_answer: str
    required_tools: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """Structured MCP tool invocation record."""

    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any] | None = None
    success: bool = True
    error: str | None = None


@dataclass
class StepTrace:
    """One reasoning/action step inside a multi-step agent workflow."""

    step_index: int
    role: str
    thought: str
    tool_call: ToolCall | None = None
    observation: str = ""
    latency_ms: float = 0.0


@dataclass
class RunResult:
    """Complete execution result and telemetry for one agent run."""

    task_id: str
    framework: str
    provider: str
    model_name: str
    final_answer: str
    expected_answer: str
    is_correct: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    retries_used: int = 0
    fallback_triggered: bool = False
    steps: list[StepTrace] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkRow:
    """Aggregated performance summary for a (framework, provider) pair."""

    framework: str
    provider: str
    model_name: str
    total_tasks: int
    accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_tokens: float
    total_cost_usd: float
    recovery_rate: float
    p99_latency_ms: float = 0.0
    grounding_rate: float = 1.0
    safety_pass_rate: float = 1.0
    cost_per_1k_tasks_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
