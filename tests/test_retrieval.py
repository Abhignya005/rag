"""Tests for dense FAISS retrieval, BM25 sparse retrieval, RRF, and reranking."""

from __future__ import annotations

from core.ingestion_service import IngestionService
from core.vector_store import FaissVectorStore
from database.db_manager import DatabaseManager
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.rank_fusion import reciprocal_rank_fusion
from retrieval.sparse_retriever import SparseRetriever


def test_dense_sparse_rrf_and_reranking(
    test_settings, test_embeddings, test_reranker
) -> None:
    db = DatabaseManager(test_settings.database_path)
    vs = FaissVectorStore(test_settings.faiss_index_dir, test_embeddings)
    sparse = SparseRetriever()
    ingestion = IngestionService(test_settings, db, vs, sparse)

    ingestion.ingest_bytes(
        "cold_chain.md",
        b"Northstar BioLabs cold chain freezers operate between -82 C and -74 C with wireless probes.",
    )
    ingestion.ingest_bytes(
        "bus_charging.md",
        b"Cascade Transit schedules overnight electric bus charging between 23:00 and 04:30.",
    )
    ingestion.ingest_bytes(
        "wire_limits.md",
        b"Aegis FinTech enforces dual-approval review for corporate wire transfers exceeding $50,000.",
    )

    dense = DenseRetriever(vs)
    hybrid = HybridRetriever(dense, sparse, reranker=test_reranker)

    dense_hits = dense.retrieve("cold chain freezers temperature", top_k=3)
    assert len(dense_hits) == 3
    assert dense_hits[0].chunk.filename == "cold_chain.md"

    sparse_hits = sparse.retrieve("electric bus charging 23:00", top_k=3)
    assert len(sparse_hits) >= 1
    assert sparse_hits[0].chunk.filename == "bus_charging.md"

    fused = reciprocal_rank_fusion(dense_hits, sparse_hits, rrf_k=60, top_k=3)
    assert len(fused) == 3
    assert all(item.rrf_score is not None and item.rrf_score > 0 for item in fused)

    hybrid_out = hybrid.retrieve("dual-approval wire transfers $50,000", test_settings)
    assert len(hybrid_out.candidates) >= 1
    assert hybrid_out.candidates[0].chunk.filename == "wire_limits.md"
    assert hybrid_out.candidates[0].rerank_score is not None


def test_empty_retrieval_handled_gracefully(
    test_settings, test_embeddings, test_reranker
) -> None:
    vs = FaissVectorStore(test_settings.faiss_index_dir, test_embeddings)
    sparse = SparseRetriever()
    dense = DenseRetriever(vs)
    hybrid = HybridRetriever(dense, sparse, reranker=test_reranker)

    assert dense.retrieve("anything") == []
    assert sparse.retrieve("anything") == []
    out = hybrid.retrieve("anything", test_settings)
    assert out.candidates == []
    out_blank = hybrid.retrieve("   ", test_settings)
    assert out_blank.candidates == []

