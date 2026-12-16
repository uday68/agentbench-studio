"""Unit tests for MCP tool schema validation and bounded conversation memory."""

from agentbench.mcp_tools import MCPToolRegistry
from agentbench.memory import ConversationMemory


def test_mcp_manifest_and_valid_tool_calls():
    reg = MCPToolRegistry()
    manifests = reg.list_manifests()
    names = {m["name"] for m in manifests}
    assert {"calculator", "dataset_lookup", "policy_checker", "sql_explainer"}.issubset(names)

    calc = reg.invoke("calculator", {"expression": "18 * 4 + 7"})
    assert calc.success is True
    assert calc.output == {"result": "79"}

    kpi = reg.invoke("dataset_lookup", {"metric_key": "q3_churn_rate"})
    assert kpi.success is True
    assert kpi.output["record"]["value"] == "14.2%"


def test_mcp_rejects_missing_or_invalid_arguments():
    reg = MCPToolRegistry()
    missing = reg.invoke("calculator", {})
    assert missing.success is False
    assert "Missing required parameter" in (missing.error or "")

    bad_type = reg.invoke("calculator", {"expression": 12345})
    assert bad_type.success is False
    assert "must be str" in (bad_type.error or "")

    unknown = reg.invoke("nonexistent_tool", {})
    assert unknown.success is False


def test_conversation_memory_sliding_window_and_facts():
    mem = ConversationMemory(max_turns=2)
    mem.add_turn("user", "first")
    mem.add_turn("assistant", "second")
    mem.add_turn("user", "third")
    turns = mem.recent_turns()
    assert len(turns) == 2
    assert [t["content"] for t in turns] == ["second", "third"]

    mem.set_fact("tenant", "acme")
    assert mem.get_fact("tenant") == "acme"
    mem.clear()
    assert mem.recent_turns() == []
