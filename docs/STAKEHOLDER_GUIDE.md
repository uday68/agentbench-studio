# Stakeholder Guide: Choosing the Right AI Architecture, Safety Controls & Cost Trade-Offs

This guide translates AgentBench Studio's technical benchmarks and ablations into plain-language guidance for product, risk, analytics, and senior leadership stakeholders.

## What We Measure Across Every AI Prototype
Every model, prompt, and workflow is evaluated across **five decision pillars**:
1. **Quality:** Answer accuracy and factual grounding against verified tool/graph evidence.
2. **Reliability:** Automatic recovery under transient API rate limits and strict tool schema adherence.
3. **Safety & Responsible AI:** `0.0%` PII leakage (emails, phones, SSNs, card PANs, API keys), `100.0%` prompt-injection blocking, `0.0%` benign query false positives, and regional fairness parity checks via SQL.
4. **Latency:** P50, P95, and P99 response times for real-time product decisions.
5. **Cost:** Token usage and USD cost per 1,000 tasks across commercial LLMs vs. open-source SLMs.

## Plain-Language Takeaways
1. **When should we use GraphRAG instead of standard RAG?**
   Standard RAG looks up isolated documents, missing hidden links across entities (like two risky accounts sharing the same emulator device or high-dispute merchant). Adding Knowledge Graph traversal (**GraphRAG**) raised multi-hop FinTech query accuracy from **75.0% to 100.0%** at under **2.2 ms P95** retrieval latency.
2. **How do we reduce LLM cost and latency without sacrificing accuracy?**
   A domain-adapted open-weights **LoRA SLM (`Llama-3.1-8B-Instruct-LoRA`)** eliminates lengthy few-shot system prompts, matching **100.0%** task accuracy while lowering token usage (`67.2` vs `155–165` avg tokens) and latency (`154 ms` P50). A **UCB1 bandit router** balances accuracy, latency, and cost automatically.
3. **Which agent framework fits which business workflow?**
   - **LangGraph / LangChain:** Best for low-latency, deterministic tool workflows and strict guardrail gating.
   - **CrewAI / AutoGen:** Best for high-stakes compliance and audit reviews where separate reviewer/critic roles justify slightly higher latency.
