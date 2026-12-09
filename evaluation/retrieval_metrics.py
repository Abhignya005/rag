"""Deterministic retrieval quality metrics (Recall@K, Precision@K, MRR, NDCG@K)."""

from __future__ import annotations

import math
from typing import Sequence


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float | None:
    """Compute Recall@K. Returns None when relevant_ids is empty (undefined)."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return None
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for item in top_k if item in rel_set)
    return round(hits / len(rel_set), 4)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float | None:
    """Compute Precision@K. Returns None when relevant_ids is empty (undefined)."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return None
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in rel_set)
    return round(hits / min(k, len(top_k)), 4)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float | None:
    """Compute Reciprocal Rank for a single query. Returns None if relevant_ids is empty."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return None
    deduped = _dedupe_preserve_order(retrieved_ids)
    for rank, item in enumerate(deduped, start=1):
        if item in rel_set:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float | None:
    """Compute binary-relevance NDCG@K. Returns None when relevant_ids is empty."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return None
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        if item in rel_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return None
    return round(dcg / idcg, 4)


def mean_defined(values: Sequence[float | None]) -> float | None:
    """Average only defined (non-None) metric values."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)

