"""Hybrid retriever combining Dense FAISS, Sparse BM25, RRF, and Cross-Encoder Reranking."""

from __future__ import annotations

import time
from dataclasses import dataclass

from config.settings import AppSettings
from database.models import RetrievedChunk
from retrieval.dense_retriever import DenseRetriever
from retrieval.rank_fusion import reciprocal_rank_fusion
from retrieval.reranker import RerankerProtocol
from retrieval.sparse_retriever import SparseRetriever


@dataclass
class HybridRetrievalOutput:
    """Structured output of hybrid retrieval including per-stage timing."""

    candidates: list[RetrievedChunk]
    dense_candidates: list[RetrievedChunk]
    sparse_candidates: list[RetrievedChunk]
    fused_candidates: list[RetrievedChunk]
    retrieval_ms: float
    reranking_ms: float
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    rrf_ms: float = 0.0


class HybridRetriever:
    """Executes Dense + Sparse -> RRF -> Cross-Encoder Reranking."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        settings: AppSettings,
        rerank_limit: int | None = None,
    ) -> HybridRetrievalOutput:
        """Run hybrid retrieval and optional cross-encoder reranking."""
        if not query or not query.strip():
            return HybridRetrievalOutput([], [], [], [], 0.0, 0.0)

        td0 = time.perf_counter()
        dense_results = self.dense_retriever.retrieve(query=query, top_k=settings.dense_top_k)
        dense_ms = (time.perf_counter() - td0) * 1000.0

        ts0 = time.perf_counter()
        sparse_results = self.sparse_retriever.retrieve(query=query, top_k=settings.sparse_top_k)
        sparse_ms = (time.perf_counter() - ts0) * 1000.0

        trrf0 = time.perf_counter()
        candidate_cap = rerank_limit if rerank_limit is not None else settings.rerank_top_k
        fused_results = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            rrf_k=settings.rrf_k,
            top_k=max(candidate_cap, settings.rerank_top_k),
        )
        rrf_ms = (time.perf_counter() - trrf0) * 1000.0
        retrieval_ms = dense_ms + sparse_ms + rrf_ms

        reranking_ms = 0.0
        final_candidates = fused_results
        if settings.enable_reranking and self.reranker is not None and fused_results:
            tr0 = time.perf_counter()
            final_candidates = self.reranker.rerank(
                query=query,
                candidates=fused_results,
                top_k=candidate_cap,
            )
            reranking_ms = (time.perf_counter() - tr0) * 1000.0

        return HybridRetrievalOutput(
            candidates=final_candidates,
            dense_candidates=dense_results,
            sparse_candidates=sparse_results,
            fused_candidates=fused_results,
            retrieval_ms=retrieval_ms,
            reranking_ms=reranking_ms,
            dense_ms=dense_ms,
            sparse_ms=sparse_ms,
            rrf_ms=rrf_ms,
        )
