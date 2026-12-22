"""Structured Model Context Protocol (MCP) tool registry and schema validator."""

from __future__ import annotations

import ast
import json
import operator
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from agentbench.graph_rag import GraphRAGRetriever, build_fintech_knowledge_graph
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

        def tavily_search_handler(args: dict[str, Any]) -> dict[str, Any]:
            query = args["query"].strip()
            max_results = int(args.get("max_results", 3))
            api_key = os.getenv("TAVILY_API_KEY")
            if api_key:
                req = urllib.request.Request(
                    "https://api.tavily.com/search",
                    data=json.dumps({"api_key": api_key, "query": query, "max_results": max_results}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return {"source": "tavily_live", "query": query, "results": data.get("results", [])[:max_results]}

            # Deterministic offline web-research fixture for CI/reproducible PoC runs
            fixtures = [
                {
                    "title": f"Enterprise Benchmark Reference: {query}",
                    "url": "https://docs.langchain.com/langgraph",
                    "snippet": "Stateful LangGraph workflows improve multi-step grounding and MCP tool reliability.",
                    "score": 0.94,
                },
                {
                    "title": "Model Context Protocol Specification",
                    "url": "https://modelcontextprotocol.io/specification",
                    "snippet": "Standardizes JSON-RPC 2.0 tool discovery and execution across deployed MCP servers.",
                    "score": 0.91,
                },
            ]
            return {"source": "tavily_offline_fixture", "query": query, "results": fixtures[:max_results]}

        graph_retriever = GraphRAGRetriever(build_fintech_knowledge_graph())

        def graphrag_handler(args: dict[str, Any]) -> dict[str, Any]:
            res = graph_retriever.retrieve(
                args["query"],
                top_k=int(args.get("top_k", 4)),
                max_hops=int(args.get("max_hops", 2)),
            )
            return {
                "matched_entities": res.matched_entities,
                "paths": res.paths,
                "evidence_texts": res.evidence_texts,
                "latency_ms": res.latency_ms,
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
        self.register(
            MCPToolSpec(
                name="tavily_search",
                description="Run web research via Tavily API (with deterministic offline fixture fallback).",
                required_params={"query": str},
                optional_params={"max_results": int},
                handler=tavily_search_handler,
            )
        )
        self.register(
            MCPToolSpec(
                name="graphrag_query",
                description="Traverse FinTech Knowledge Graph via Personalized PageRank and multi-hop GraphRAG.",
                required_params={"query": str},
                optional_params={"top_k": int, "max_hops": int},
                handler=graphrag_handler,
            )
        )
