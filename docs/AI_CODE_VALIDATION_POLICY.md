# AI Coding Agent Workflow & Code Validation Policy

This repository is engineered with disciplined **human-in-the-loop review, testing, and validation** over AI coding assistants (such as Claude Code, OpenAI Codex, and GitHub Copilot).

## Mandatory Pre-Merge Validation Gates

1. **Static AST & Security Audit (`agentbench.code_validator`):**
   - Rejects dynamic execution (`eval`, `exec`, `__import__`), `subprocess(..., shell=True)`, f-string SQL interpolation, and hardcoded API/cloud secret patterns.
   - Verifies syntax validity and public function docstrings before tests run.
2. **Deterministic Regression & Safety Gates (`pytest -v`):**
   - Every AI-assisted or manual patch must keep 100% of unit, integration, GraphRAG, guardrail, and SQL store tests passing offline without external credentials.
3. **Evaluation Non-Regression Check (`ModelUpgradeGate`):**
   - Prompt, model, and routing changes must verify zero regression across quality, groundedness, safety, P95/P99 latency, and cost per 1,000 tasks.
4. **Scope & Honesty Audit:**
   - Benchmark reports and READMEs distinguish deterministic offline simulations from live API runs and report exact measured outcomes only.
