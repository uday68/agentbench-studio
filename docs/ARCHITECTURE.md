# AgentBench Studio — Technical Architecture

## 1. Design Goals
1. **Framework Portability:** Run identical multi-step tasks across **LangChain**, **CrewAI**, and **AutoGen** through a single `BaseAgentAdapter` contract.
2. **Protocol Standardization (MCP):** Expose internal capabilities (`calculator`, `dataset_lookup`, `policy_checker`, `sql_explainer`) as schema-validated Model Context Protocol (MCP) tool manifests.
3. **Resilience & Cost Control:** Handle transient API failures (`HTTP 429 / 5xx`) with exponential backoff retries and deterministic failover from OpenAI API to Hugging Face open-weights models.
4. **Cloud Observability:** Emit structured `RunResult` telemetry to **AWS S3** and **AWS Lambda** (with automatic local JSONL spooling in offline/dev environments).

## 2. Execution Flow
1. `AgentTask` enters via CLI (`agentbench.benchmark`), REST (`FastAPI`), or UI (`Streamlit`).
2. `ResilientExecutor` wraps `adapter.run(task, primary_provider, memory)`.
3. Each framework adapter maintains working state in `ConversationMemory` and validates tool arguments through `MCPToolRegistry.invoke()`.
4. On `TransientProviderError`, `ResilientExecutor` retries with exponential backoff (`2^attempt * base`), then fails over to `fallback_provider`.
5. `TraceSink` persists the complete step-by-step trace locally and forwards to AWS S3/Lambda when configured.
