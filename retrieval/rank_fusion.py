"""Reciprocal Rank Fusion (RRF) for combining dense and sparse retrieval lists."""

from __future__ import annotations

from database.models import RetrievedChunk


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """
    Fuse dense and sparse retrieval rankings using Reciprocal Rank Fusion:
        RRF(d) = sum_{r in rankings} 1 / (rrf_k + rank_r(d))
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")

    fused_map: dict[str, RetrievedChunk] = {}

    for item in dense_results:
        cid = item.chunk_id
        rank = item.dense_rank or item.final_rank or 1
        contribution = 1.0 / (rrf_k + rank)
        fused_map[cid] = RetrievedChunk(
            chunk=item.chunk,
            dense_score=item.dense_score,
            dense_rank=rank,
            rrf_score=contribution,
            retrieval_method="hybrid_rrf",
        )

    for item in sparse_results:
        cid = item.chunk_id
        rank = item.sparse_rank or item.final_rank or 1
        contribution = 1.0 / (rrf_k + rank)
        if cid in fused_map:
            existing = fused_map[cid]
            existing.sparse_score = item.sparse_score
            existing.sparse_rank = rank
            existing.rrf_score = (existing.rrf_score or 0.0) + contribution
        else:
            fused_map[cid] = RetrievedChunk(
                chunk=item.chunk,
                sparse_score=item.sparse_score,
                sparse_rank=rank,
                rrf_score=contribution,
                retrieval_method="hybrid_rrf",
            )

    fused_list = sorted(
        fused_map.values(),
        key=lambda x: (
            x.rrf_score or 0.0,
            x.dense_score if x.dense_score is not None else -1.0,
            x.sparse_score if x.sparse_score is not None else -1.0,
        ),
        reverse=True,
    )

    if top_k is not None:
        fused_list = fused_list[:top_k]

    for idx, item in enumerate(fused_list, start=1):
        item.final_rank = idx

    return fused_list

