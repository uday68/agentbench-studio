"""Streamlit PoC dashboard for stakeholders and framework/model comparisons."""

from __future__ import annotations

import pandas as pd

from agentbench.benchmark import run_benchmark
from agentbench.frameworks import ADAPTER_REGISTRY, ResilientExecutor
from agentbench.models import AgentTask
from agentbench.providers import build_provider


def render_dashboard() -> None:
    import streamlit as st  # type: ignore

    st.set_page_config(page_title="AgentBench Studio", layout="wide")
    st.title("AgentBench Studio — GenAI Agent Prototyping & Benchmark PoC")
    st.caption("Compare LangChain, CrewAI, and AutoGen across OpenAI API and Hugging Face models.")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Interactive Agent Sandbox")
        framework = st.selectbox("Agent Framework", ["langchain", "crewai", "autogen"])
        provider = st.selectbox("Primary LLM Provider", ["openai", "huggingface"])
        tool = st.selectbox("MCP Tool", ["calculator", "dataset_lookup", "policy_checker"])
        prompt = st.text_input("Task Prompt", "Compute 24 * 6 + 7 using MCP calculator.")

        if st.button("Run Agent Task"):
            task = AgentTask(
                task_id="ui-001",
                category="multi_step_tool",
                prompt=prompt,
                expected_answer="151",
                required_tools=[tool],
                metadata={"expression": "24 * 6 + 7", "metric_key": "q3_churn_rate", "topic": "fallback_routing"},
            )
            res = ResilientExecutor().execute(
                ADAPTER_REGISTRY[framework](),
                task,
                build_provider(provider),
                fallback_provider=build_provider("huggingface"),
            )
            st.success(f"Answer: {res.final_answer} ({res.latency_ms:.1f} ms | ${res.estimated_cost_usd:.5f})")
            st.json(res.to_dict())

    with col2:
        st.subheader("150-Task Benchmark Comparison")
        n_tasks = st.slider("Tasks per Configuration", min_value=30, max_value=150, value=150, step=30)
        rows, _ = run_benchmark(n_tasks=n_tasks)
        df = pd.DataFrame([r.to_dict() for r in rows])
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df.set_index("framework")[["p50_latency_ms", "p95_latency_ms"]])


if __name__ == "__main__":  # pragma: no cover
    render_dashboard()
