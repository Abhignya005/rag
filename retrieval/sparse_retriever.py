"""Sparse keyword retriever using BM25Okapi."""

from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from database.models import ChunkRecord, RetrievedChunk


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 indexing and querying."""
    return re.findall(r"[a-z0-9_]+", text.lower())


class SparseRetriever:
    """BM25 keyword retriever synchronized with indexed chunks."""

    def __init__(self, chunks: Sequence[ChunkRecord] | None = None) -> None:
        self._chunks: list[ChunkRecord] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.build_index(chunks)

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def build_index(self, chunks: Sequence[ChunkRecord]) -> None:
        """Build or rebuild the in-memory BM25 index from chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize_text(c.chunk_text) or ["_empty_"] for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 15) -> list[RetrievedChunk]:
        """Return top-k chunks scored by BM25 keyword relevance."""
        if self._bm25 is None or not self._chunks or not query or not query.strip():
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_indices = sorted(
            range(len(self._chunks)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: list[RetrievedChunk] = []
        rank = 1
        for idx in scored_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    sparse_score=score,
                    sparse_rank=rank,
                    final_rank=rank,
                    retrieval_method="sparse_bm25",
                )
            )
            rank += 1
            if len(results) >= top_k:
                break
        return results

