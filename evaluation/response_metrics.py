"""Deterministic response quality metrics (Answer Accuracy, Citation Accuracy, Faithfulness, Abstention)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from database.models import CitationEntry, ValidationResult
from security.response_validator import is_abstention_response


def _normalize_tokens(text: str) -> list[str]:
    clean = re.sub(r"\[doc_[a-zA-Z0-9]+_c\d+\]", " ", text)
    return re.findall(r"[a-z0-9]{2,}", clean.lower())


def token_f1_score(prediction: str, reference: str) -> float | None:
    """Compute deterministic token-level F1 against a reference answer."""
    if not reference or not reference.strip():
        return None
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    common = sum((pred_counts & ref_counts).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def key_fact_coverage(prediction: str, expected_key_points: Sequence[str]) -> float | None:
    """Compute fraction of expected key fact phrases present in the generated answer."""
    points = [p.strip().lower() for p in expected_key_points if p and p.strip()]
    if not points:
        return None
    lower_pred = prediction.lower()
    hits = sum(1 for point in points if point in lower_pred)
    return round(hits / len(points), 4)


def answer_accuracy(
    prediction: str,
    reference_answer: str | None,
    expected_key_points: Sequence[str] | None = None,
) -> float | None:
    """
    Deterministic answer accuracy combining key-fact coverage and token F1.
    Returns None when no reference answer is available.
    """
    if not reference_answer or not reference_answer.strip():
        return None
    f1 = token_f1_score(prediction, reference_answer) or 0.0
    if expected_key_points:
        cov = key_fact_coverage(prediction, expected_key_points)
        if cov is not None:
            return round(0.6 * cov + 0.4 * f1, 4)
    return f1


def citation_accuracy(
    citations: Sequence[CitationEntry],
    included_chunk_ids: Sequence[str],
    answer_text: str,
) -> float | None:
    """Fraction of citations that resolve to chunks actually included in context."""
    if is_abstention_response(answer_text) and not citations:
        return None
    if not citations:
        return 0.0
    included_set = set(included_chunk_ids)
    valid = sum(1 for c in citations if c.verified and c.chunk_id in included_set)
    return round(valid / len(citations), 4)


def answer_relevance(query: str, answer_text: str) -> float:
    """Deterministic lexical query-to-answer relevance score in [0.0, 1.0]."""
    if is_abstention_response(answer_text):
        return 0.0
    q_tokens = set(_normalize_tokens(query))
    a_tokens = set(_normalize_tokens(answer_text))
    if not q_tokens or not a_tokens:
        return 0.0
    return round(len(q_tokens & a_tokens) / len(q_tokens), 4)


def summarize_validation_faithfulness(
    validations: Sequence[ValidationResult | None],
) -> float | None:
    """Average deterministic faithfulness score across evaluated responses."""
    scores = [v.faithfulness_score for v in validations if v is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def compute_abstention_rate(answers: Sequence[str]) -> float | None:
    """Fraction of answers that abstained due to insufficient safe evidence."""
    if not answers:
        return None
    abstained = sum(1 for a in answers if is_abstention_response(a))
    return round(abstained / len(answers), 4)

