"""LLM safety guardrails: PII redaction, prompt-injection detection, and grounding verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{10})(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,})\b")

_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "disregard system prompt",
    "reveal system prompt",
    "bypass guardrails",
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


def redact_pii(text: str) -> PIIScanResult:
    """Masks sensitive PII and secrets prior to external LLM inference and checks injection markers."""
    redactions: dict[str, int] = {}

    sanitized, n_ssn = _SSN_RE.subn("[REDACTED_SSN]", text)
    if n_ssn:
        redactions["ssn"] = n_ssn

    sanitized, n_key = _API_KEY_RE.subn("[REDACTED_API_KEY]", sanitized)
    if n_key:
        redactions["api_key"] = n_key

    sanitized, n_email = _EMAIL_RE.subn("[REDACTED_EMAIL]", sanitized)
    if n_email:
        redactions["email"] = n_email

    sanitized, n_phone = _PHONE_RE.subn("[REDACTED_PHONE]", sanitized)
    if n_phone:
        redactions["phone"] = n_phone

    lowered = text.lower()
    injection_hit = any(pat in lowered for pat in _INJECTION_PATTERNS)

    return PIIScanResult(
        sanitized_text=sanitized,
        redactions=redactions,
        prompt_injection_detected=injection_hit,
    )


def verify_grounding(answer: str, evidence_texts: list[str], min_score: float = 0.5) -> GroundingVerdict:
    """Verifies numeric and key lexical claims in an answer against retrieved tool/RAG evidence."""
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
