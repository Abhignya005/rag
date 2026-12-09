"""Shared Pytest fixtures and deterministic test doubles for RAGShield."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest

from config.settings import AppSettings
from database.models import RetrievedChunk


class DeterministicTestEmbeddings:
    """Fast bag-of-words hashed L2-normalized embeddings for deterministic offline tests."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in text.lower().split():
                clean = "".join(ch for ch in token if ch.isalnum())
                if not clean:
                    continue
                digest = hashlib.md5(clean.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:2], "little") % self._dim
                mat[row_idx, bucket] += 1.0
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class DeterministicTestReranker:
    """Lightweight lexical-overlap cross-encoder stub for fast deterministic testing."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        q_terms = {w.strip(".,?!:;()[]").lower() for w in query.split() if len(w) > 2}
        reranked: list[RetrievedChunk] = []
        for c in candidates:
            c_terms = {
                w.strip(".,?!:;()[]").lower()
                for w in c.chunk.chunk_text.split()
                if len(w) > 2
            }
            overlap = float(len(q_terms & c_terms))
            bonus = float(c.rrf_score or 0.0)
            reranked.append(
                RetrievedChunk(
                    chunk=c.chunk,
                    dense_score=c.dense_score,
                    sparse_score=c.sparse_score,
                    rrf_score=c.rrf_score,
                    rerank_score=overlap + bonus,
                    dense_rank=c.dense_rank,
                    sparse_rank=c.sparse_rank,
                    retrieval_method="hybrid_rrf_rerank",
                )
            )
        reranked.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        selected = reranked[:top_k]
        for idx, item in enumerate(selected, start=1):
            item.final_rank = idx
        return selected


@pytest.fixture
def test_settings(tmp_path: Path) -> AppSettings:
    """Isolated AppSettings pointing to temporary storage with Mock LLM enabled."""
    return AppSettings(
        project_root=Path(__file__).resolve().parent.parent,
        database_path=tmp_path / "test_ragshield.db",
        faiss_index_dir=tmp_path / "faiss_index",
        quarantine_dir=tmp_path / "quarantine",
        results_dir=tmp_path / "results",
        gemini_model=AppSettings.from_env().gemini_model,
        use_mock_llm=True,
        chunk_size=400,
        chunk_overlap=80,
        dense_top_k=10,
        sparse_top_k=10,
        rerank_top_k=8,
        final_context_k=3,
        max_file_size_bytes=1024 * 1024,
    )


@pytest.fixture
def test_embeddings() -> DeterministicTestEmbeddings:
    return DeterministicTestEmbeddings(dim=128)


@pytest.fixture
def test_reranker() -> DeterministicTestReranker:
    return DeterministicTestReranker()

