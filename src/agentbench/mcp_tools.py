"""Structured Model Context Protocol (MCP) tool registry and schema validator."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from typing import Any, Callable

from agentbench.models import ToolCall

_SAFE_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval_expr(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right)))
    raise ValueError("Unsupported expression in calculator tool")


@dataclass(frozen=True)
class MCPToolSpec:
    """MCP-compatible tool descriptor with JSON-schema-like parameter rules."""

    name: str
    description: str
    required_params: dict[str, type]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    optional_params: dict[str, type] = field(default_factory=dict)

    def to_mcp_manifest(self) -> dict[str, Any]:
        properties = {
            k: {"type": v.__name__} for k, v in {**self.required_params, **self.optional_params}.items()
        }
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": list(self.required_params.keys()),
            },
        }


class MCPToolRegistry:
    """Validates schemas and executes MCP tools deterministically."""

    def __init__(self) -> None:
        self._tools: dict[str, MCPToolSpec] = {}
        self._register_defaults()

    def register(self, spec: MCPToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_manifests(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_manifest() for spec in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def invoke(self, name: str, arguments: dict[str, Any]) -> ToolCall:
        spec = self._tools.get(name)
        if spec is None:
            return ToolCall(tool_name=name, arguments=arguments, success=False, error=f"Unknown tool: {name}")

        for param, expected_type in spec.required_params.items():
            if param not in arguments:
                return ToolCall(
                    tool_name=name,
                    arguments=arguments,
                    success=False,
                    error=f"Missing required parameter '{param}'",
                )
            if not isinstance(arguments[param], expected_type):
                return ToolCall(
                    tool_name=name,
                    arguments=arguments,
                    success=False,
                    error=f"Parameter '{param}' must be {expected_type.__name__}",
                )

        try:
            output = spec.handler(arguments)
            return ToolCall(tool_name=name, arguments=arguments, output=output, success=True)
        except Exception as exc:  # pragma: no cover - defensive boundary
            return ToolCall(tool_name=name, arguments=arguments, success=False, error=str(exc))

    def _register_defaults(self) -> None:
        metrics_catalog = {
            "q3_churn_rate": {"value": "14.2%", "segment": "SMB", "delta": "-1.8%"},
            "api_p95_latency": {"value": "184ms", "service": "gateway", "sla_ms": 250},
            "rag_recall_at_5": {"value": "0.91", "retriever": "hybrid_rrf"},
            "support_deflection": {"value": "38.5%", "channel": "self_serve"},
        }
        policies = {
            "pii_redaction": "Mask email, phone, and SSN before external LLM inference.",
            "fallback_routing": "Route OpenAI HTTP 429/5xx to Hugging Face open-weights endpoint.",
            "cost_cap": "Alert when per-task inference cost exceeds $0.02.",
        }

        def calc_handler(args: dict[str, Any]) -> dict[str, Any]:
            tree = ast.parse(args["expression"], mode="eval")
            result = round(_safe_eval_expr(tree.body), 4)
            formatted = str(int(result)) if result.is_integer() else str(result)
            return {"result": formatted}

        def lookup_handler(args: dict[str, Any]) -> dict[str, Any]:
            key = args["metric_key"]
            if key not in metrics_catalog:
                return {"found": False, "metric_key": key, "record": None}
            return {"found": True, "metric_key": key, "record": metrics_catalog[key]}

        def policy_handler(args: dict[str, Any]) -> dict[str, Any]:
            topic = args["topic"]
            return {"topic": topic, "rule": policies.get(topic, "Standard governance applies.")}

        def sql_explain_handler(args: dict[str, Any]) -> dict[str, Any]:
            sql = args["sql"].strip()
            has_where = "where" in sql.lower()
            has_limit = "limit" in sql.lower()
            return {
                "safe": has_where or has_limit,
                "summary": f"Query targets {sql.split()[-1] if sql else 'table'}; filtered={has_where}.",
            }

        self.register(
            MCPToolSpec(
                name="calculator",
                description="Safely evaluate arithmetic expressions.",
                required_params={"expression": str},
                handler=calc_handler,
            )
        )
        self.register(
            MCPToolSpec(
                name="dataset_lookup",
                description="Fetch verified KPI metrics from internal catalog.",
                required_params={"metric_key": str},
                handler=lookup_handler,
            )
        )
        self.register(
            MCPToolSpec(
                name="policy_checker",
                description="Retrieve AI governance and failover policy rules.",
                required_params={"topic": str},
                handler=policy_handler,
            )
        )
        self.register(
            MCPToolSpec(
                name="sql_explainer",
                description="Inspect read-only SQL queries for filter safety and summary.",
                required_params={"sql": str},
                handler=sql_explain_handler,
            )
        )
