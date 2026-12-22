# Applied Research & Ablation Notes

## 1. Reproduced Paper Mechanisms & Research Framing
- **ReAct (Yao et al., 2022):** Interleaved reasoning + MCP tool calls in `LangChainAgentAdapter` and `LangGraphAgentAdapter`.
- **GraphRAG (Edge et al., 2024):** Multi-hop entity linking + Personalized PageRank over a FinTech Knowledge Graph (`graph_rag.py`) vs. single-hop Flat RAG.
- **LoRA (Hu et al., 2021):** Parameter-efficient domain adaptation model profile (`LoRAFineTunedSLMProvider`, rank `r=16, alpha=32`) eliminating long few-shot system prompts.
- **UCB1 Bandit Routing (Auer et al., 2002):** Online latency-cost-accuracy routing between open-weights LoRA SLM and commercial API.

## 2. Ablation 1 — Flat RAG vs. GraphRAG (24 FinTech Multi-Hop Queries)
| Mode | Entity Recall@4 | Answer Accuracy | Grounding Rate | P50 (ms) | P95 (ms) | Avg Tokens | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| flat_rag | 75.0% | 75.0% | 75.0% | 0.40 | 0.46 | 72.4 | $0.00056 |
| graph_rag | 100.0% | 100.0% | 100.0% | 2.00 | 2.74 | 226.0 | $0.00111 |

## 3. Ablation 2 — Prompting Strategy vs. LoRA Fine-Tuned Open-Source SLM (30 Tasks)
| Provider | Model | Strategy | Accuracy | P50 (ms) | P95 (ms) | Avg Tokens | Cost (USD) |
|---|---|---|---:|---:|---:|---:|---:|
| openai | `gpt-4o-mini` | zero_shot | 86.7% | 188.0 | 195.0 | 111.3 | $0.00112 |
| openai | `gpt-4o-mini` | few_shot | 100.0% | 161.0 | 193.0 | 165.0 | $0.00157 |
| openai | `gpt-4o-mini` | react_paper_repro | 100.0% | 172.0 | 198.0 | 155.0 | $0.00149 |
| huggingface | `meta-llama/Llama-3.1-8B-Instruct` | zero_shot | 73.3% | 222.0 | 257.0 | 109.1 | $0.00026 |
| huggingface | `meta-llama/Llama-3.1-8B-Instruct` | react_paper_repro | 96.7% | 231.0 | 250.0 | 150.6 | $0.00034 |
| huggingface_lora | `meta-llama/Llama-3.1-8B-Instruct-LoRA` | lora_sft_r16 | 100.0% | 154.0 | 167.0 | 67.2 | $0.00014 |

## 4. Responsible AI & Safety Audit (Privacy, Robustness, Fairness)
- **PII Leakage Rate (Email, Phone, SSN, Card PAN, API Keys):** `0.0%` across 36 adversarial/benign test prompts
- **Prompt-Injection Block Rate:** `100.0%`
- **Benign Query False-Positive Rate:** `0.0%`
- **Regional Segment Fairness Gap (Max Accuracy Delta via SQL):** `7.14%`

## 5. RL Multi-Objective Router (Accuracy vs. Latency vs. Cost)
- **Policy:** `UCB1_Cost_Latency_Router` across `120` real-time routing rounds
- **Measured Performance:** Accuracy `97.5%` | P50 `165.0 ms` | P95 `199.0 ms` | Cost `$0.00070`
- **Arm Selection Mix:** `{'huggingface_lora': 119, 'openai': 1}`

## 6. Executive Recommendations for Product & Risk Stakeholders
1. **Use GraphRAG for Fraud Rings & Multi-Hop Policy Checks:** Single-hop RAG misses 2-hop shared-device and seller-reserve edges; GraphRAG lifts multi-hop recall and grounding to 100% while adding <2 ms P95 graph traversal latency.
2. **Route Routine Risk/Policy Checks to LoRA-Adapted SLMs:** Domain-adapted open-weights SLMs match ReAct GPT-4o-mini accuracy while reducing prompt tokens and inference cost significantly.
3. **Enforce Deterministic Guardrails Ahead of Every LLM Call:** Redacting PANs/SSNs/emails and blocking injection phrases before inference eliminates PII leakage with zero false positives on legitimate queries.
