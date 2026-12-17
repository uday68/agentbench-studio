# AgentBench Studio

Multi-framework autonomous AI agent prototyping, protocol evaluation, and LLM benchmarking suite comparing **LangChain**, **CrewAI**, and **AutoGen** across **OpenAI API** and **Hugging Face** open-weights models.

## Key Capabilities

- **Multi-Framework Agent Execution:** Unified adapter layer for **LangChain** (ReAct tool loop), **LangGraph** (stateful graph nodes with safety & grounding gates), **CrewAI** (role-delegated researcher/reviewer crew), and **AutoGen** (assistant + critic reflection loop).
- **Deployable MCP Server, Client & Tavily Research:** JSON-RPC 2.0 **MCP Server & Client** (`mcp_server.py`), schema-validated tools including **Tavily web research** (`tavily_search`), `calculator`, `dataset_lookup`, `policy_checker`, and `sql_explainer`, plus `ContextWindowManager` token budgeting & chunk reranking.
- **Safety Guardrails & Zero-Regression Upgrades:** PII redaction & prompt-injection prevention (`guardrails.py`), LLM grounding verification against retrieved evidence, and `ModelUpgradeGate` regression checks for safe model upgrades.
- **150+ Task Benchmark Engine:** Evaluates reasoning, structured extraction, and multi-step tool workflows on **P50/P95 latency**, **token cost (USD)**, **accuracy**, and **recovery rate**.
- **FastAPI & Streamlit PoC + AWS Telemetry:** REST API (`FastAPI`), interactive stakeholder dashboard (`Streamlit`), and trace logging to **AWS S3** and **AWS Lambda** (with local JSONL fallback for offline testing).
- **Stakeholder Documentation:** Plain-language [Stakeholder Guide](docs/STAKEHOLDER_GUIDE.md), [Technical Architecture](docs/ARCHITECTURE.md), and [150-Task Benchmark Report](docs/BENCHMARK_REPORT.md).

## Architecture

```mermaid
flowchart LR
    U[User / Benchmark Suite 150+ Tasks] --> API[FastAPI PoC Service]
    U --> UI[Streamlit Dashboard]
    API --> EX[Resilient Executor + Retry / Fallback]
    EX --> FW[Agent Adapters: LangChain / CrewAI / AutoGen]
    FW --> MCP[MCP Tool Registry + Memory State]
    FW --> LLM[Providers: OpenAI API / Hugging Face]
    EX --> AWS[AWS S3 + Lambda Trace Sink]
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run the 150-task benchmark suite (offline simulation or live API keys)
PYTHONPATH=src python3 -m agentbench.benchmark --tasks 150 --report docs/BENCHMARK_REPORT.md

# Run automated tests
PYTHONPATH=src pytest -v

# Start FastAPI PoC & Streamlit Dashboard (when optional web extras installed)
PYTHONPATH=src uvicorn agentbench.api:app --reload --port 8000
PYTHONPATH=src streamlit run src/agentbench/dashboard.py
```

## Environment Variables (Optional Live Mode)

- `OPENAI_API_KEY`: Enables live `OpenAIProvider` calls.
- `HF_TOKEN`: Enables live `HuggingFaceProvider` Inference API calls.
- `AWS_S3_BUCKET` & `AWS_LAMBDA_FUNCTION`: Enables live `boto3` S3 trace archival and Lambda event invocation.

Without keys set, all adapters, MCP tools, memory state, retries, and the 150-task benchmark engine run deterministically offline for reproducible CI/CD verification.
