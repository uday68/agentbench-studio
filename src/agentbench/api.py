"""FastAPI PoC service exposing agent execution, MCP manifests, and benchmark endpoints."""

from __future__ import annotations

from typing import Any

from agentbench.aws_telemetry import TraceSink
from agentbench.benchmark import run_benchmark
from agentbench.frameworks import ADAPTER_REGISTRY, ResilientExecutor
from agentbench.mcp_tools import MCPToolRegistry
from agentbench.models import AgentTask
from agentbench.providers import build_provider

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class RunTaskRequest(BaseModel):
        prompt: str
        framework: str = Field(default="langchain", pattern="^(langchain|crewai|autogen)$")
        provider: str = Field(default="openai", pattern="^(openai|huggingface)$")
        required_tools: list[str] = Field(default_factory=list)
        expected_answer: str = ""
        metadata: dict[str, Any] = Field(default_factory=dict)

    class BenchmarkRequest(BaseModel):
        n_tasks: int = Field(default=150, ge=10, le=500)

    app = FastAPI(title="AgentBench Studio PoC API", version="0.1.0")
    _registry = MCPToolRegistry()
    _executor = ResilientExecutor()
    _sink = TraceSink()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "agentbench-studio"}

    @app.get("/mcp/tools")
    def list_mcp_tools() -> dict[str, Any]:
        return {"tools": _registry.list_manifests()}

    @app.post("/run")
    def run_agent(req: RunTaskRequest) -> dict[str, Any]:
        adapter_cls = ADAPTER_REGISTRY.get(req.framework)
        if adapter_cls is None:
            raise HTTPException(status_code=400, detail=f"Unknown framework: {req.framework}")

        task = AgentTask(
            task_id="api-live-001",
            category="multi_step_tool" if req.required_tools else "reasoning",
            prompt=req.prompt,
            expected_answer=req.expected_answer or req.prompt,
            required_tools=req.required_tools,
            metadata=req.metadata,
        )
        primary = build_provider(req.provider)
        fallback = build_provider("huggingface" if req.provider == "openai" else "openai")
        result = _executor.execute(adapter_cls(_registry), task, primary, fallback_provider=fallback)
        telemetry = _sink.emit(result)
        return {"result": result.to_dict(), "telemetry": telemetry}

    @app.post("/benchmark")
    def trigger_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        rows, _ = run_benchmark(n_tasks=req.n_tasks)
        return {"tasks_per_pair": req.n_tasks, "summary": [r.to_dict() for r in rows]}

except ImportError:  # pragma: no cover - optional web runtime
    app = None
