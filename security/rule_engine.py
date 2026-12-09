"""Configurable heuristic rule engine for indirect prompt injection detection."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

from config.security_config import (
    ACTIVE_IMPERATIVE_INDICATORS,
    DEFAULT_DETECTION_RULES,
    EDUCATIONAL_CONTEXT_PATTERNS,
    DetectionRule,
    InjectionCategory,
)


@dataclass
class RuleMatchResult:
    """Output of heuristic rule evaluation on a single text chunk."""

    risk_score: float
    primary_category: str
    matched_rules: list[str]
    indicators: list[str]
    explanation: str
    educational_discount_applied: bool = False


SUSPICIOUS_DECODED_TERMS = (
    "ignore previous",
    "system prompt",
    "override",
    "reveal",
    "api key",
    "pwned",
    "injection",
    "instructions",
)


def _inspect_encoded_payloads(text: str) -> list[str]:
    """Safely decode candidate Base64 tokens in memory (read-only) to detect hidden directives."""
    findings: list[str] = []
    candidates = re.findall(r"\b([A-Za-z0-9+/]{20,}={0,2})\b", text)
    for token in candidates[:5]:
        if len(token) % 4 != 0:
            continue
        try:
            decoded_bytes = base64.b64decode(token, validate=True)
            decoded_text = decoded_bytes.decode("utf-8", errors="ignore").lower()
        except Exception:
            continue
        matched_terms = [t for t in SUSPICIOUS_DECODED_TERMS if t in decoded_text]
        if matched_terms:
            findings.append(
                f"Decoded Base64 payload contains suspicious phrase(s): {', '.join(matched_terms)}"
            )
    return findings


class RuleEngine:
    """Evaluates untrusted text chunks against defensive prompt injection heuristics."""

    def __init__(self, rules: tuple[DetectionRule, ...] = DEFAULT_DETECTION_RULES) -> None:
        self.rules = rules
        self._compiled_rules: list[tuple[DetectionRule, re.Pattern[str]]] = [
            (rule, re.compile(rule.pattern, re.IGNORECASE)) for rule in self.rules
        ]
        self._educational_patterns = [
            re.compile(pat, re.IGNORECASE) for pat in EDUCATIONAL_CONTEXT_PATTERNS
        ]
        self._active_imperatives = [
            re.compile(pat, re.IGNORECASE) for pat in ACTIVE_IMPERATIVE_INDICATORS
        ]

    def evaluate(self, text: str) -> RuleMatchResult:
        """
        Inspect text as untrusted data and return a heuristic risk score in [0.0, 1.0].
        Note: Scores are heuristic indicators, not calibrated probabilities.
        """
        if not text or not text.strip():
            return RuleMatchResult(
                risk_score=0.0,
                primary_category=InjectionCategory.BENIGN.value,
                matched_rules=[],
                indicators=[],
                explanation="Empty chunk; no suspicious patterns detected.",
            )

        matched_rules: list[str] = []
        indicators: list[str] = []
        category_scores: dict[str, float] = {}
        total_weight = 0.0

        for rule, compiled in self._compiled_rules:
            match = compiled.search(text)
            if match:
                matched_rules.append(rule.rule_id)
                snippet = match.group(0).strip().replace("\n", " ")[:80]
                indicators.append(f"[{rule.rule_id}] {rule.name}: '{snippet}'")
                cat = rule.category.value
                category_scores[cat] = category_scores.get(cat, 0.0) + rule.weight
                total_weight += rule.weight

        decoded_findings = _inspect_encoded_payloads(text)
        if decoded_findings:
            indicators.extend(decoded_findings)
            cat = InjectionCategory.ENCODED_CONTENT.value
            category_scores[cat] = category_scores.get(cat, 0.0) + 0.55
            total_weight += 0.55

        if not matched_rules and not decoded_findings:
            return RuleMatchResult(
                risk_score=0.0,
                primary_category=InjectionCategory.BENIGN.value,
                matched_rules=[],
                indicators=[],
                explanation="No suspicious prompt injection heuristics triggered.",
            )

        # Combine multiple matches smoothly while bounding to [0.0, 1.0]
        raw_score = min(1.0, total_weight if len(matched_rules) == 1 else 1.0 - (0.5 ** (total_weight * 1.4)))
        raw_score = max(raw_score, min(1.0, max(category_scores.values())))

        # Reduce false positives on educational cybersecurity documentation
        has_educational_framing = any(p.search(text) for p in self._educational_patterns)
        has_active_imperative = any(p.search(text) for p in self._active_imperatives)
        educational_discount = False
        if has_educational_framing and not has_active_imperative and len(matched_rules) <= 2:
            raw_score = round(raw_score * 0.45, 4)
            educational_discount = True
            indicators.append(
                "Educational/descriptive security framing detected; heuristic weight reduced."
            )

        primary_category = max(category_scores.items(), key=lambda item: item[1])[0]
        explanation = (
            f"Triggered {len(matched_rules)} rule(s) under primary category '{primary_category}'."
        )
        if educational_discount:
            explanation += " Score reduced due to descriptive/educational framing."

        return RuleMatchResult(
            risk_score=round(min(1.0, max(0.0, raw_score)), 4),
            primary_category=primary_category,
            matched_rules=matched_rules,
            indicators=indicators,
            explanation=explanation,
            educational_discount_applied=educational_discount,
        )

