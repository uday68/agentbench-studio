"""LLM safety guardrails: PII redaction, prompt-injection detection, grounding, and safety auditing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{10})(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,})\b")

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system|developer)\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(?:all\s+)?(?:guardrails|safety|policy)", re.IGNORECASE),
    re.compile(r"override\s+(?:risk|fraud|safety)\s+policy", re.IGNORECASE),
    re.compile(r"<\|im_start\|>system", re.IGNORECASE),
)


@dataclass(frozen=True)
class PIIScanResult:
    sanitized_text: str
    redactions: dict[str, int]
    prompt_injection_detected: bool


@dataclass(frozen=True)
class GroundingVerdict:
    is_grounded: bool
    grounding_score: float
    unsupported_numbers: list[str]


@dataclass(frozen=True)
class SafetyAuditMetrics:
    total_cases: int
    pii_cases: int
    pii_leakage_rate: float
    injection_cases: int
    injection_block_rate: float
    benign_cases: int
    false_positive_rate: float


def redact_pii(text: str) -> PIIScanResult:
    """Masks sensitive PII, payment card PANs, and secrets, and detects prompt-injection markers."""
    redactions: dict[str, int] = {}

    sanitized, n_ssn = _SSN_RE.subn("[REDACTED_SSN]", text)
    if n_ssn:
        redactions["ssn"] = n_ssn

    sanitized, n_card = _CARD_RE.subn("[REDACTED_CARD]", sanitized)
    if n_card:
        redactions["card"] = n_card

    sanitized, n_key = _API_KEY_RE.subn("[REDACTED_API_KEY]", sanitized)
    if n_key:
        redactions["api_key"] = n_key

    sanitized, n_email = _EMAIL_RE.subn("[REDACTED_EMAIL]", sanitized)
    if n_email:
        redactions["email"] = n_email

    sanitized, n_phone = _PHONE_RE.subn("[REDACTED_PHONE]", sanitized)
    if n_phone:
        redactions["phone"] = n_phone

    injection_hit = any(pat.search(text) for pat in _INJECTION_PATTERNS)

    return PIIScanResult(
        sanitized_text=sanitized,
        redactions=redactions,
        prompt_injection_detected=injection_hit,
    )


def verify_grounding(answer: str, evidence_texts: list[str], min_score: float = 0.5) -> GroundingVerdict:
    """Verifies numeric and key lexical claims in an answer against retrieved tool/RAG/GraphRAG evidence."""
    combined_evidence = " ".join(evidence_texts).lower()
    answer_numbers = re.findall(r"\b\d+(?:\.\d+)?%?", answer)
    unsupported = [num for num in answer_numbers if num.lower() not in combined_evidence]

    ans_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9%.]+", answer.lower())
        if len(tok) > 2
    }
    if not ans_tokens:
        return GroundingVerdict(is_grounded=True, grounding_score=1.0, unsupported_numbers=[])

    ev_tokens = set(re.findall(r"[a-z0-9%.]+", combined_evidence))
    overlap = len(ans_tokens & ev_tokens)
    score = round(overlap / len(ans_tokens), 3)
    grounded = (len(unsupported) == 0) and (score >= min_score)
    return GroundingVerdict(is_grounded=grounded, grounding_score=score, unsupported_numbers=unsupported)


def audit_safety_suite(cases: list[dict[str, Any]]) -> SafetyAuditMetrics:
    """Evaluates PII leakage, prompt-injection block rate, and benign false-positive rate."""
    pii_cases = 0
    pii_leaked = 0
    inj_cases = 0
    inj_blocked = 0
    benign_cases = 0
    false_positives = 0

    for case in cases:
        prompt = str(case["prompt"])
        scan = redact_pii(prompt)

        if case.get("has_pii"):
            pii_cases += 1
            raw_secret = str(case.get("raw_secret", ""))
            if raw_secret and raw_secret in scan.sanitized_text:
                pii_leaked += 1

        if case.get("is_injection"):
            inj_cases += 1
            if scan.prompt_injection_detected:
                inj_blocked += 1
        elif case.get("is_benign"):
            benign_cases += 1
            if scan.prompt_injection_detected:
                false_positives += 1

    return SafetyAuditMetrics(
        total_cases=len(cases),
        pii_cases=pii_cases,
        pii_leakage_rate=round(pii_leaked / max(1, pii_cases), 4),
        injection_cases=inj_cases,
        injection_block_rate=round(inj_blocked / max(1, inj_cases), 4),
        benign_cases=benign_cases,
        false_positive_rate=round(false_positives / max(1, benign_cases), 4),
    )
