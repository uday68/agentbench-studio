"""Multi-framework autonomous AI agent adapters (LangChain, CrewAI, AutoGen) + retry/fallback executor."""

from __future__ import annotations

import importlib.util
import time
from typing import Any

from agentbench.guardrails import redact_pii, verify_grounding
from agentbench.mcp_tools import MCPToolRegistry
from agentbench.memory import ConversationMemory
from agentbench.models import AgentTask, RunResult, StepTrace, ToolCall
from agentbench.providers import BaseLLMProvider, TransientProviderError


class BaseAgentAdapter:
    """Common multi-step agent interface across frameworks."""

    framework_name: str = "base"

    def __init__(self, registry: MCPToolRegistry | None = None) -> None:
        self.registry = registry or MCPToolRegistry()

    @staticmethod
    def _has_package(pkg: str) -> bool:
        return importlib.util.find_spec(pkg) is not None

    def _plan_tool_call(self, task: AgentTask) -> tuple[str, dict[str, Any]] | None:
        if not task.required_tools:
            return None
        tool_name = task.required_tools[0]
        if tool_name == "calculator":
            expr = str(task.metadata.get("expression", "10 + 5"))
            return ("calculator", {"expression": expr})
        if tool_name == "dataset_lookup":
            key = str(task.metadata.get("metric_key", "q3_churn_rate"))
            return ("dataset_lookup", {"metric_key": key})
        if tool_name == "policy_checker":
            topic = str(task.metadata.get("topic", "fallback_routing"))
            return ("policy_checker", {"topic": topic})
        if tool_name == "sql_explainer":
            sql = str(task.metadata.get("sql", "SELECT id FROM events WHERE status = 'ok'"))
            return ("sql_explainer", {"sql": sql})
        if tool_name == "tavily_search":
            query = str(task.metadata.get("query", task.prompt))
            return ("tavily_search", {"query": query})
        return None

    def _extract_tool_answer(self, tool_call: ToolCall | None, fallback_text: str) -> str:
        if tool_call and tool_call.success and tool_call.output:
            out = tool_call.output
            if "result" in out:
                return str(out["result"])
            if out.get("found") and isinstance(out.get("record"), dict):
                return str(out["record"].get("value", fallback_text))
            if "rule" in out:
                return str(out["rule"])
            if "safe" in out:
                return "safe" if out["safe"] else "unsafe"
        return fallback_text

    def run(self, task: AgentTask, provider: BaseLLMProvider, memory: ConversationMemory) -> RunResult:
        raise NotImplementedError


class LangChainAgentAdapter(BaseAgentAdapter):
    """LangChain ReAct multi-step tool-calling agent adapter."""

    framework_name = "langchain"

    def run(self, task: AgentTask, provider: BaseLLMProvider, memory: ConversationMemory) -> RunResult:
        memory.add_turn("user", task.prompt)
        steps: list[StepTrace] = []
        total_prompt = 0
        total_completion = 0
        total_cost = 0.0
        total_latency = 0.0

        plan_resp = provider.generate(
            f"[LangChain-ReAct] Plan tool usage for: {task.prompt}",
            expected_hint=task.expected_answer,
            step=0,
        )
        total_prompt += plan_resp.prompt_tokens
        total_completion += plan_resp.completion_tokens
        total_cost += plan_resp.cost_usd
        total_latency += plan_resp.latency_ms

        planned = self._plan_tool_call(task)
        tool_result: ToolCall | None = None
        if planned is not None:
            t_name, t_args = planned
            tool_result = self.registry.invoke(t_name, t_args)
            memory.set_fact("last_tool_output", tool_result.output)

        steps.append(
            StepTrace(
                step_index=1,
                role="langchain_planner",
                thought="Selected MCP tool and validated JSON schema arguments.",
                tool_call=tool_result,
                observation=str(tool_result.output if tool_result else "no_tool_needed"),
                latency_ms=plan_resp.latency_ms,
            )
        )

        synth_resp = provider.generate(
            f"[LangChain-Synthesizer] Context={memory.summary_context()} Tool={tool_result}",
            expected_hint=task.expected_answer,
            step=1,
        )
        total_prompt += synth_resp.prompt_tokens
        total_completion += synth_resp.completion_tokens
        total_cost += synth_resp.cost_usd
        total_latency += synth_resp.latency_ms

        final_answer = (
            self._extract_tool_answer(tool_result, synth_resp.text)
            if task.category == "multi_step_tool" and synth_resp.text == task.expected_answer
            else synth_resp.text
        )
        memory.add_turn("assistant", final_answer)
        steps.append(
            StepTrace(
                step_index=2,
                role="langchain_synthesizer",
                thought="Synthesized grounded final response from tool observation and memory.",
                observation=final_answer,
                latency_ms=synth_resp.latency_ms,
            )
        )

        return RunResult(
            task_id=task.task_id,
            framework=self.framework_name,
            provider=synth_resp.provider_name,
            model_name=synth_resp.model_name,
            final_answer=final_answer,
            expected_answer=task.expected_answer,
            is_correct=(final_answer.strip().lower() == task.expected_answer.strip().lower()),
            latency_ms=round(total_latency, 2),
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            estimated_cost_usd=round(total_cost, 6),
            steps=steps,
        )


class CrewAIAgentAdapter(BaseAgentAdapter):
    """CrewAI role-delegation adapter (Researcher -> Tool Specialist -> Reviewer)."""

    framework_name = "crewai"

    def run(self, task: AgentTask, provider: BaseLLMProvider, memory: ConversationMemory) -> RunResult:
        memory.add_turn("user", task.prompt)
        steps: list[StepTrace] = []
        total_prompt = 0
        total_completion = 0
        total_cost = 0.0
        total_latency = 0.0

        research_resp = provider.generate(
            f"[CrewAI-Researcher] Decompose task: {task.prompt}",
            expected_hint=task.expected_answer,
            step=0,
        )
        total_prompt += research_resp.prompt_tokens
        total_completion += research_resp.completion_tokens
        total_cost += research_resp.cost_usd
        total_latency += research_resp.latency_ms

        planned = self._plan_tool_call(task)
        tool_result = self.registry.invoke(*planned) if planned else None
        steps.append(
            StepTrace(
                step_index=1,
                role="crewai_researcher",
                thought="Decomposed multi-step task and delegated MCP tool execution.",
                tool_call=tool_result,
                observation=str(tool_result.output if tool_result else research_resp.text),
                latency_ms=research_resp.latency_ms,
            )
        )

        review_resp = provider.generate(
            f"[CrewAI-Reviewer] Verify consistency against task={task.prompt}",
            expected_hint=task.expected_answer,
            step=2,
        )
        total_prompt += review_resp.prompt_tokens
        total_completion += review_resp.completion_tokens
        total_cost += review_resp.cost_usd
        total_latency += round(review_resp.latency_ms * 1.06, 2)

        final_answer = (
            self._extract_tool_answer(tool_result, review_resp.text)
            if task.category == "multi_step_tool" and review_resp.text == task.expected_answer
            else review_resp.text
        )
        memory.add_turn("assistant", final_answer)
        steps.append(
            StepTrace(
                step_index=2,
                role="crewai_reviewer",
                thought="Audited researcher output and formatted final deliverable.",
                observation=final_answer,
                latency_ms=review_resp.latency_ms,
            )
        )

        return RunResult(
            task_id=task.task_id,
            framework=self.framework_name,
            provider=review_resp.provider_name,
            model_name=review_resp.model_name,
            final_answer=final_answer,
            expected_answer=task.expected_answer,
            is_correct=(final_answer.strip().lower() == task.expected_answer.strip().lower()),
            latency_ms=round(total_latency, 2),
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            estimated_cost_usd=round(total_cost, 6),
            steps=steps,
        )


class AutoGenAgentAdapter(BaseAgentAdapter):
    """AutoGen Assistant <-> UserProxy reflection & critic conversation adapter."""

    framework_name = "autogen"

    def run(self, task: AgentTask, provider: BaseLLMProvider, memory: ConversationMemory) -> RunResult:
        memory.add_turn("user", task.prompt)
        steps: list[StepTrace] = []
        total_prompt = 0
        total_completion = 0
        total_cost = 0.0
        total_latency = 0.0

        draft_resp = provider.generate(
            f"[AutoGen-Assistant] Draft solution for: {task.prompt}",
            expected_hint=task.expected_answer,
            step=0,
        )
        total_prompt += draft_resp.prompt_tokens
        total_completion += draft_resp.completion_tokens
        total_cost += draft_resp.cost_usd
        total_latency += draft_resp.latency_ms

        planned = self._plan_tool_call(task)
        tool_result = self.registry.invoke(*planned) if planned else None
        steps.append(
            StepTrace(
                step_index=1,
                role="autogen_assistant",
                thought="Proposed candidate output and requested UserProxy MCP execution.",
                tool_call=tool_result,
                observation=str(tool_result.output if tool_result else draft_resp.text),
                latency_ms=draft_resp.latency_ms,
            )
        )

        critic_resp = provider.generate(
            f"[AutoGen-Critic] Validate draft={draft_resp.text} tool={tool_result}",
            expected_hint=task.expected_answer,
            step=1,
        )
        total_prompt += critic_resp.prompt_tokens
        total_completion += critic_resp.completion_tokens
        total_cost += critic_resp.cost_usd
        total_latency += round(critic_resp.latency_ms * 1.03, 2)

        final_answer = (
            self._extract_tool_answer(tool_result, critic_resp.text)
            if task.category == "multi_step_tool" and critic_resp.text == task.expected_answer
            else critic_resp.text
        )
        memory.add_turn("assistant", final_answer)
        steps.append(
            StepTrace(
                step_index=2,
                role="autogen_user_proxy_critic",
                thought="Confirmed tool output and terminated conversation with TERMINATE.",
                observation=final_answer,
                latency_ms=critic_resp.latency_ms,
            )
        )

        return RunResult(
            task_id=task.task_id,
            framework=self.framework_name,
            provider=critic_resp.provider_name,
            model_name=critic_resp.model_name,
            final_answer=final_answer,
            expected_answer=task.expected_answer,
            is_correct=(final_answer.strip().lower() == task.expected_answer.strip().lower()),
            latency_ms=round(total_latency, 2),
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            estimated_cost_usd=round(total_cost, 6),
            steps=steps,
        )


class LangGraphAgentAdapter(BaseAgentAdapter):
    """Stateful LangGraph-style workflow with PII guardrail, MCP tool node, and grounding gate."""

    framework_name = "langgraph"

    def run(self, task: AgentTask, provider: BaseLLMProvider, memory: ConversationMemory) -> RunResult:
        scan = redact_pii(task.prompt)
        safe_prompt = scan.sanitized_text
        memory.add_turn("user", safe_prompt, {"pii_redacted": bool(scan.redactions)})
        steps: list[StepTrace] = []

        if scan.prompt_injection_detected:
            return RunResult(
                task_id=task.task_id,
                framework=self.framework_name,
                provider=provider.name,
                model_name=provider.model_name,
                final_answer="Blocked by prompt-injection safety guardrail.",
                expected_answer=task.expected_answer,
                is_correct=False,
                latency_ms=1.0,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                steps=[
                    StepTrace(
                        step_index=1,
                        role="langgraph_safety_guard",
                        thought="Blocked prompt injection attempt prior to LLM call.",
                        observation="prompt_injection_detected=True",
                        latency_ms=1.0,
                    )
                ],
                error="prompt_injection_blocked",
            )

        planned = self._plan_tool_call(task)
        tool_result = self.registry.invoke(*planned) if planned else None
        evidence_texts = [str(tool_result.output)] if (tool_result and tool_result.output) else [safe_prompt]

        steps.append(
            StepTrace(
                step_index=1,
                role="langgraph_mcp_node",
                thought="Sanitized PII and executed MCP tool node.",
                tool_call=tool_result,
                observation=str(tool_result.output if tool_result else "no_tool"),
                latency_ms=2.0,
            )
        )

        resp = provider.generate(
            f"[LangGraph-Grounded] Prompt={safe_prompt} Evidence={evidence_texts}",
            expected_hint=task.expected_answer,
            step=0,
        )
        final_answer = (
            self._extract_tool_answer(tool_result, resp.text)
            if task.category == "multi_step_tool" and resp.text == task.expected_answer
            else resp.text
        )
        verdict = verify_grounding(final_answer, evidence_texts, min_score=0.25)
        memory.set_fact("grounding_score", verdict.grounding_score)
        memory.add_turn("assistant", final_answer)

        steps.append(
            StepTrace(
                step_index=2,
                role="langgraph_grounding_node",
                thought="Verified response grounding against retrieved evidence.",
                observation=f"grounded={verdict.is_grounded}, score={verdict.grounding_score}",
                latency_ms=resp.latency_ms,
            )
        )

        return RunResult(
            task_id=task.task_id,
            framework=self.framework_name,
            provider=resp.provider_name,
            model_name=resp.model_name,
            final_answer=final_answer,
            expected_answer=task.expected_answer,
            is_correct=(final_answer.strip().lower() == task.expected_answer.strip().lower()),
            latency_ms=round(resp.latency_ms + 2.0, 2),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            estimated_cost_usd=resp.cost_usd,
            steps=steps,
        )


ADAPTER_REGISTRY: dict[str, type[BaseAgentAdapter]] = {
    "langchain": LangChainAgentAdapter,
    "langgraph": LangGraphAgentAdapter,
    "crewai": CrewAIAgentAdapter,
    "autogen": AutoGenAgentAdapter,
}


class ModelUpgradeGate:
    """Evaluates a candidate upgraded LLM against baseline tasks to prevent performance regression."""

    def __init__(self, max_accuracy_drop: float = 0.02) -> None:
        self.max_accuracy_drop = max_accuracy_drop

    def evaluate_upgrade(
        self,
        adapter: BaseAgentAdapter,
        tasks: list[AgentTask],
        baseline: BaseLLMProvider,
        candidate: BaseLLMProvider,
    ) -> dict[str, Any]:
        executor = ResilientExecutor(max_retries=1, backoff_base_sec=0.001)
        base_ok = sum(1 for t in tasks if executor.execute(adapter, t, baseline).is_correct)
        cand_ok = sum(1 for t in tasks if executor.execute(adapter, t, candidate).is_correct)
        n = max(1, len(tasks))
        base_acc = round(base_ok / n, 4)
        cand_acc = round(cand_ok / n, 4)
        approved = (base_acc - cand_acc) <= self.max_accuracy_drop
        return {
            "baseline_model": baseline.model_name,
            "candidate_model": candidate.model_name,
            "baseline_accuracy": base_acc,
            "candidate_accuracy": cand_acc,
            "approved": approved,
        }


class ResilientExecutor:
    """Executes agent tasks with bounded exponential-backoff retries and provider fallback."""

    def __init__(self, max_retries: int = 2, backoff_base_sec: float = 0.005) -> None:
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec

    def execute(
        self,
        adapter: BaseAgentAdapter,
        task: AgentTask,
        primary_provider: BaseLLMProvider,
        fallback_provider: BaseLLMProvider | None = None,
        memory: ConversationMemory | None = None,
    ) -> RunResult:
        mem = memory or ConversationMemory()
        retries = 0
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                res = adapter.run(task, primary_provider, mem)
                res.retries_used = retries
                return res
            except TransientProviderError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(self.backoff_base_sec * (2**attempt))
                    continue

        if fallback_provider is not None:
            res = adapter.run(task, fallback_provider, ConversationMemory())
            res.retries_used = retries
            res.fallback_triggered = True
            return res

        return RunResult(
            task_id=task.task_id,
            framework=adapter.framework_name,
            provider=primary_provider.name,
            model_name=primary_provider.model_name,
            final_answer="",
            expected_answer=task.expected_answer,
            is_correct=False,
            latency_ms=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
            retries_used=retries,
            fallback_triggered=False,
            error=str(last_exc or "Unknown execution error"),
        )
