# AgentBench Studio

Multi-framework AI agent evaluation, Knowledge Graph / GraphRAG retrieval, Responsible AI safety auditing, and cost-latency-accuracy benchmarking suite comparing **LangChain**, **LangGraph**, **CrewAI**, and **AutoGen** across **OpenAI API**, **Hugging Face** open-weights models, and **LoRA-adapted SLMs**.

## Key Capabilities

- **Multi-Framework Agent Execution (`frameworks.py`):** Unified adapter layer for **LangChain** (ReAct tool loop), **LangGraph** (stateful graph nodes with PII & grounding gates), **CrewAI** (role-delegated researcher/reviewer crew), and **AutoGen** (assistant + critic reflection loop), with exponential-backoff retry and automatic failover.
- **Knowledge Graph & GraphRAG (`graph_rag.py`):** Models entity relationships (`Customer` ↔ `Device` ↔ `Seller` ↔ `Policy` ↔ `Product`) via multi-hop BFS traversal + Personalized PageRank, outperforming single-hop Flat RAG on multi-hop FinTech fraud/risk/credit queries (`100.0%` vs `75.0%` accuracy).
- **Deployable MCP Server, Client & Tools (`mcp_server.py`, `mcp_tools.py`):** JSON-RPC 2.0 **MCP Server & Client** exposing `graphrag_query`, `tavily_search`, `calculator`, `dataset_lookup`, `policy_checker`, and `sql_explainer` plus `ContextWindowManager` token budgeting.
- **5-Dimension Benchmark & Ablation Suite (`benchmark.py`, `experiments.py`):**
  - Evaluates **150+ tasks** per configuration on **Quality (Accuracy, Grounding)**, **Reliability (Fault Recovery)**, **Safety (PII Redaction, Prompt-Injection Block Rate, Segment Fairness Parity)**, **Latency (P50 / P95 / P99)**, and **Cost (Tokens & USD/1k tasks)**.
  - Reproduces and ablates **ReAct** prompting, **Zero-Shot vs Few-Shot vs LoRA (`r=16, alpha=32`)**, **Flat RAG vs GraphRAG**, and a **UCB1 Contextual Bandit Router** optimizing accuracy, latency, and cost.
- **SQL Evaluation Dataset & Trace Store (`sql_store.py`):** Persists structured benchmark metrics and unstructured prompt/response logs in SQLite (`eval_store.db`) for CTE/window aggregations and regional fairness audits.
- **AI-Generated Code Validation Gate (`code_validator.py`):** AST static/security gate verifying patches from AI coding assistants (e.g., Claude Code, OpenAI Codex, GitHub Copilot) alongside `ModelUpgradeGate` regression checks.
- **OWASP, AuthZ & Threat Model Security Auditor (`security_audit.py`):** Scans application code and HTTP/API/LLM logs for OWASP Top 10 (SQLi, SSRF, XSS, weak crypto), least-privilege AuthN/AuthZ flaws, and AI risks, generating [Threat Model & Risk Report](docs/THREAT_MODEL_AND_RISK_REPORT.md) (`18/18 pytest` passing).
- **FastAPI, Streamlit & AWS Telemetry (`api.py`, `dashboard.py`, `aws_telemetry.py`):** REST API, interactive dashboard, and trace logging to **AWS S3 / Lambda** (with deterministic offline JSONL fallback).
- **Stakeholder & Research Documentation:** Plain-language [Stakeholder Guide](docs/STAKEHOLDER_GUIDE.md), [Threat Model & Risk Report](docs/THREAT_MODEL_AND_RISK_REPORT.md), [Applied Research & Ablation Notes](docs/ABLATION_AND_RESEARCH_NOTES.md), [150-Task Benchmark Report](docs/BENCHMARK_REPORT.md), [AI Code Validation Policy](docs/AI_CODE_VALIDATION_POLICY.md), and [Technical Architecture](docs/ARCHITECTURE.md).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run automated tests (18/18 offline deterministic)
PYTHONPATH=src pytest -v

# Run 150-task multi-framework benchmark, ablations, & OWASP/STRIDE security audit
PYTHONPATH=src python3 -m agentbench.benchmark --tasks 150 --report docs/BENCHMARK_REPORT.md
PYTHONPATH=src python3 -m agentbench.experiments
PYTHONPATH=src python3 -m agentbench.security_audit

# Launch FastAPI PoC & Streamlit Dashboard
PYTHONPATH=src uvicorn agentbench.api:app --reload --port 8000
PYTHONPATH=src streamlit run src/agentbench/dashboard.py
```

## Offline vs. Live Mode

Set `OPENAI_API_KEY`, `HF_TOKEN`, `TAVILY_API_KEY`, `AWS_S3_BUCKET`, or `AWS_LAMBDA_FUNCTION` to exercise live cloud providers. Without keys set, all agent adapters, GraphRAG, safety/fairness audits, SQLite evals, and benchmark/ablation suites run deterministically offline for reproducible CI/CD verification.
