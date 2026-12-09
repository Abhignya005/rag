"""Cross-encoder reranking module for hybrid retrieval candidates."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Protocol, Sequence

from core.embeddings import ModelLoadError
from database.models import RetrievedChunk

logger = logging.getLogger("ragshield.reranker")


class RerankerProtocol(Protocol):
    """Interface for reranking candidate chunks for a user query."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]: ...


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    """Cache CrossEncoder model instances across pipeline calls."""
    try:
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder reranker: %s", model_name)
        return CrossEncoder(model_name, device="cpu")
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load cross-encoder model '{model_name}' ({exc})."
        ) from exc


class CrossEncoderReranker:
    """Reranks retrieved chunks using a pretrained MS MARCO cross-encoder."""

    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._model = _load_cross_encoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk_text) pairs and return top-k reranked candidates."""
        if not candidates or not query.strip():
            return []

        candidate_list = list(candidates)
        model = self._get_model()
        pairs = [(query, c.chunk.chunk_text) for c in candidate_list]
        scores = model.predict(pairs, show_progress_bar=False)

        reranked: list[RetrievedChunk] = []
        for candidate, score in zip(candidate_list, scores):
            reranked.append(
                RetrievedChunk(
                    chunk=candidate.chunk,
                    dense_score=candidate.dense_score,
                    sparse_score=candidate.sparse_score,
                    rrf_score=candidate.rrf_score,
                    rerank_score=float(score),
                    dense_rank=candidate.dense_rank,
                    sparse_rank=candidate.sparse_rank,
                    retrieval_method="hybrid_rrf_rerank",
                )
            )

        reranked.sort(key=lambda x: x.rerank_score if x.rerank_score is not None else -1e9, reverse=True)
        selected = reranked[:top_k]
        for idx, item in enumerate(selected, start=1):
            item.final_rank = idx
        return selected

