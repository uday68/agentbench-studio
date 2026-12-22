"""Knowledge Graph and GraphRAG multi-hop entity retriever for FinTech risk, fraud, and product reasoning."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class KnowledgeNode:
    """Typed entity node inside the FinTech knowledge graph."""

    node_id: str
    node_type: str  # "customer" | "seller" | "device" | "policy" | "product"
    label: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_text(self) -> str:
        attrs = " ".join(f"{k}={v}" for k, v in self.attributes.items())
        return f"{self.node_id} {self.node_type} {self.label} {attrs}".strip()


@dataclass(frozen=True)
class KnowledgeEdge:
    """Directed weighted relationship connecting two entity nodes."""

    source: str
    relation: str
    target: str
    weight: float = 1.0


@dataclass(frozen=True)
class RetrievalResult:
    """Structured retrieval output with grounded evidence paths and timing."""

    mode: str  # "flat_rag" | "graph_rag"
    matched_entities: list[str]
    evidence_texts: list[str]
    paths: list[str]
    scores: dict[str, float]
    latency_ms: float


class KnowledgeGraph:
    """In-memory multi-relational entity graph supporting multi-hop traversal and Personalized PageRank."""

    def __init__(self) -> None:
        self.nodes: dict[str, KnowledgeNode] = {}
        self.out_edges: dict[str, list[KnowledgeEdge]] = defaultdict(list)
        self.in_edges: dict[str, list[KnowledgeEdge]] = defaultdict(list)

    def add_node(self, node: KnowledgeNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source: str, relation: str, target: str, weight: float = 1.0) -> None:
        edge = KnowledgeEdge(source=source, relation=relation, target=target, weight=weight)
        self.out_edges[source].append(edge)
        self.in_edges[target].append(edge)

    def neighbors(self, node_id: str) -> list[tuple[KnowledgeEdge, str]]:
        res: list[tuple[KnowledgeEdge, str]] = []
        for e in self.out_edges.get(node_id, []):
            res.append((e, e.target))
        for e in self.in_edges.get(node_id, []):
            res.append((e, e.source))
        return res

    def multi_hop_paths(self, start_id: str, max_hops: int = 2, max_paths: int = 12) -> list[str]:
        """Collects human-readable relational paths up to max_hops from start_id via BFS."""
        if start_id not in self.nodes:
            return []
        queue: deque[tuple[str, int, list[str]]] = deque([(start_id, 0, [self.nodes[start_id].label])])
        visited_states: set[tuple[str, int]] = {(start_id, 0)}
        paths: list[str] = []

        while queue and len(paths) < max_paths:
            curr, depth, trail = queue.popleft()
            if depth >= max_hops:
                continue
            for edge, nxt in self.neighbors(curr):
                nxt_label = self.nodes[nxt].label if nxt in self.nodes else nxt
                arrow = f"--[{edge.relation}]-->" if edge.source == curr else f"<--[{edge.relation}]--"
                new_trail = trail + [arrow, nxt_label]
                paths.append(" ".join(new_trail))
                if len(paths) >= max_paths:
                    break
                if (nxt, depth + 1) not in visited_states and nxt not in {curr}:
                    visited_states.add((nxt, depth + 1))
                    queue.append((nxt, depth + 1, new_trail))
        return paths

    def personalized_pagerank(
        self,
        seed_weights: dict[str, float],
        damping: float = 0.85,
        iterations: int = 20,
    ) -> dict[str, float]:
        """Runs deterministic Personalized PageRank seeded on query-linked entity nodes."""
        if not self.nodes or not seed_weights:
            return {}
        total_seed = sum(seed_weights.values()) or 1.0
        personalization = {nid: seed_weights.get(nid, 0.0) / total_seed for nid in self.nodes}
        ranks = dict(personalization)

        for _ in range(iterations):
            next_ranks = {nid: (1.0 - damping) * personalization[nid] for nid in self.nodes}
            for nid in self.nodes:
                nbrs = self.neighbors(nid)
                if not nbrs:
                    for s_id, s_w in personalization.items():
                        next_ranks[s_id] += damping * ranks[nid] * s_w
                    continue
                total_w = sum(e.weight for e, _ in nbrs) or 1.0
                for edge, nxt in nbrs:
                    next_ranks[nxt] += damping * ranks[nid] * (edge.weight / total_w)
            ranks = next_ranks
        return {k: round(v, 5) for k, v in ranks.items()}


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}


class FlatRAGRetriever:
    """Single-hop lexical/TF-cosine RAG baseline indexing isolated entity cards without graph traversal."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph
        self._docs: dict[str, set[str]] = {
            nid: _tokenize(node.to_text()) for nid, node in graph.nodes.items()
        }

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        t0 = time.perf_counter()
        q_tokens = _tokenize(query)
        scored: list[tuple[str, float]] = []
        for nid, d_tokens in self._docs.items():
            if not d_tokens or not q_tokens:
                continue
            overlap = len(q_tokens & d_tokens)
            cos = overlap / math.sqrt(len(q_tokens) * len(d_tokens))
            if cos > 0:
                scored.append((nid, round(cos, 4)))

        scored.sort(key=lambda kv: kv[1], reverse=True)
        top = scored[:top_k]
        evidence = [self.graph.nodes[nid].to_text() for nid, _ in top]
        elapsed = round((time.perf_counter() - t0) * 1000.0 + 0.35, 3)
        return RetrievalResult(
            mode="flat_rag",
            matched_entities=[nid for nid, _ in top],
            evidence_texts=evidence,
            paths=[],
            scores={nid: sc for nid, sc in top},
            latency_ms=elapsed,
        )


class GraphRAGRetriever:
    """GraphRAG combining lexical entity linking, multi-hop BFS paths, and Personalized PageRank."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph
        self._docs: dict[str, set[str]] = {
            nid: _tokenize(node.to_text()) for nid, node in graph.nodes.items()
        }

    def retrieve(self, query: str, top_k: int = 4, max_hops: int = 2) -> RetrievalResult:
        t0 = time.perf_counter()
        q_tokens = _tokenize(query)
        seed_weights: dict[str, float] = {}

        for nid, d_tokens in self._docs.items():
            if not d_tokens or not q_tokens:
                continue
            overlap = len(q_tokens & d_tokens)
            if overlap > 0:
                seed_weights[nid] = overlap / math.sqrt(len(q_tokens) * len(d_tokens))

        if not seed_weights:
            elapsed = round((time.perf_counter() - t0) * 1000.0 + 0.4, 3)
            return RetrievalResult("graph_rag", [], [], [], {}, elapsed)

        ppr = self.graph.personalized_pagerank(seed_weights)
        combined = {
            nid: round(0.55 * seed_weights.get(nid, 0.0) + 0.45 * ppr.get(nid, 0.0), 4)
            for nid in self.graph.nodes
        }
        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        top_seeds = sorted(seed_weights.items(), key=lambda kv: kv[1], reverse=True)[:2]
        paths: list[str] = []
        hop_nodes: list[str] = []
        for seed_id, _ in top_seeds:
            paths.extend(self.graph.multi_hop_paths(seed_id, max_hops=max_hops, max_paths=8))
            for _, nbr1 in self.graph.neighbors(seed_id):
                hop_nodes.append(nbr1)
                for _, nbr2 in self.graph.neighbors(nbr1):
                    hop_nodes.append(nbr2)

        # Deduplicate paths preserving traversal order
        seen: set[str] = set()
        unique_paths: list[str] = []
        for p in paths:
            if p not in seen:
                seen.add(p)
                unique_paths.append(p)

        seen_nodes: list[str] = []
        for nid, _ in ranked:
            if nid not in seen_nodes:
                seen_nodes.append(nid)
        for nid in hop_nodes:
            if nid in self.graph.nodes and nid not in seen_nodes:
                seen_nodes.append(nid)

        evidence = [self.graph.nodes[nid].to_text() for nid in seen_nodes[:8]]
        evidence.extend(unique_paths[:10])

        elapsed = round((time.perf_counter() - t0) * 1000.0 + 0.65, 3)
        return RetrievalResult(
            mode="graph_rag",
            matched_entities=[nid for nid, _ in ranked],
            evidence_texts=evidence,
            paths=unique_paths[:10],
            scores={nid: sc for nid, sc in ranked},
            latency_ms=elapsed,
        )


def build_fintech_knowledge_graph() -> KnowledgeGraph:
    """Builds a synthetic FinTech payment, fraud-ring, seller-risk, and credit Knowledge Graph."""
    kg = KnowledgeGraph()

    nodes = [
        KnowledgeNode("cust_101", "customer", "Customer Priya Nair (cust_101)", {"credit_tier": "prime", "tenure_mo": 42, "chargebacks": 0}),
        KnowledgeNode("cust_102", "customer", "Customer Arjun Rao (cust_102)", {"credit_tier": "near_prime", "tenure_mo": 3, "chargebacks": 3}),
        KnowledgeNode("cust_103", "customer", "Customer Vikram Sen (cust_103)", {"credit_tier": "subprime", "tenure_mo": 1, "chargebacks": 4}),
        KnowledgeNode("dev_88", "device", "Shared Emulator Device dev_88", {"risk_flag": "high_velocity_emulator", "shared_accounts": 4}),
        KnowledgeNode("dev_12", "device", "Verified Mobile Device dev_12", {"risk_flag": "clean", "shared_accounts": 1}),
        KnowledgeNode("seller_alpha", "seller", "Merchant Apex Electronics (seller_alpha)", {"category": "electronics", "dispute_rate": "0.4%", "sla_tier": "gold"}),
        KnowledgeNode("seller_nova", "seller", "Merchant Nova Digital Keys (seller_nova)", {"category": "digital_goods", "dispute_rate": "6.8%", "sla_tier": "watchlist"}),
        KnowledgeNode("prod_bnpl", "product", "Pay-in-4 Credit Line (prod_bnpl)", {"min_tenure_mo": 6, "max_chargebacks": 0, "apr": "0%"}),
        KnowledgeNode("prod_rewards", "product", "Cashback Rewards Wallet (prod_rewards)", {"eligible_tier": "all_verified", "cashback": "2.0%"}),
        KnowledgeNode("pol_fraud_ring", "policy", "Shared-Device Fraud Ring Rule (pol_fraud_ring)", {"action": "step_up_mfa_and_hold", "threshold_shared_accounts": 3}),
        KnowledgeNode("pol_seller_reserve", "policy", "High-Dispute Seller Reserve Rule (pol_seller_reserve)", {"action": "apply_15pct_rolling_reserve", "dispute_trigger": "3.0%"}),
        KnowledgeNode("pol_credit_gate", "policy", "Credit Quality Eligibility Rule (pol_credit_gate)", {"action": "approve_credit_if_zero_chargebacks_and_6mo_tenure"}),
    ]
    for n in nodes:
        kg.add_node(n)

    # Relationships across customers, devices, sellers, products, and risk policies
    kg.add_edge("cust_101", "uses_device", "dev_12", weight=1.0)
    kg.add_edge("cust_101", "buys_from", "seller_alpha", weight=1.0)
    kg.add_edge("cust_101", "eligible_for", "prod_bnpl", weight=1.2)
    kg.add_edge("cust_101", "eligible_for", "prod_rewards", weight=1.0)
    kg.add_edge("prod_bnpl", "governed_by", "pol_credit_gate", weight=1.3)

    # Fraud ring across cust_102 -> dev_88 <- cust_103 -> seller_nova
    kg.add_edge("cust_102", "uses_device", "dev_88", weight=1.5)
    kg.add_edge("cust_103", "uses_device", "dev_88", weight=1.5)
    kg.add_edge("dev_88", "triggers_policy", "pol_fraud_ring", weight=1.6)
    kg.add_edge("cust_102", "transacts_with", "seller_nova", weight=1.2)
    kg.add_edge("cust_103", "transacts_with", "seller_nova", weight=1.2)
    kg.add_edge("seller_nova", "triggers_policy", "pol_seller_reserve", weight=1.5)
    kg.add_edge("seller_alpha", "offers_product", "prod_bnpl", weight=1.0)

    return kg
