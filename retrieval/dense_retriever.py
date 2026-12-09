"""Dense semantic retriever backed by FAISS and normalized SentenceTransformer embeddings."""

from __future__ import annotations

from core.vector_store import FaissVectorStore
from database.models import RetrievedChunk


class DenseRetriever:
    """Performs semantic similarity retrieval over the FAISS vector store."""

    def __init__(self, vector_store: FaissVectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 15) -> list[RetrievedChunk]:
        """Return top-k chunks ordered by descending cosine similarity."""
        if not query or not query.strip() or self.vector_store.is_empty():
            return []

        matches = self.vector_store.search(query=query, top_k=top_k)
        results: list[RetrievedChunk] = []
        for rank, (chunk, score) in enumerate(matches, start=1):
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=float(score),
                    dense_rank=rank,
                    final_rank=rank,
                    retrieval_method="dense_faiss",
                )
            )
        return results

