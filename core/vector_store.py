"""Persistent FAISS vector store with safe JSON metadata mapping."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

from core.embeddings import EmbeddingProvider
from core.metadata_manager import MetadataManager
from database.models import ChunkRecord

logger = logging.getLogger("ragshield.vector_store")


class VectorStoreError(RuntimeError):
    """Raised on FAISS index persistence or validation errors."""


class FaissVectorStore:
    """FAISS IndexFlatIP wrapper using L2-normalized vectors for cosine similarity."""

    def __init__(
        self,
        index_dir: Path | str,
        embedding_provider: EmbeddingProvider,
        index_filename: str = "index.faiss",
        metadata_filename: str = "metadata.json",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / index_filename
        self.metadata = MetadataManager(self.index_dir / metadata_filename)
        self.embedding_provider = embedding_provider
        self.index: faiss.Index | None = None

    @property
    def total_vectors(self) -> int:
        if self.index is None:
            return 0
        return int(self.index.ntotal)

    def is_empty(self) -> bool:
        return self.total_vectors == 0

    def load(self) -> bool:
        """Load persisted FAISS index and JSON metadata safely if both exist."""
        if not self.index_path.exists() or not self.metadata.metadata_path.exists():
            self.index = None
            self.metadata.clear()
            return False
        try:
            loaded_ok = self.metadata.load()
            if not loaded_ok:
                return False
            self.index = faiss.read_index(str(self.index_path))
            if self.index.ntotal != len(self.metadata.chunk_ids):
                raise VectorStoreError(
                    "FAISS vector count does not match metadata chunk count; rebuild required."
                )
            return True
        except Exception as exc:
            logger.warning("Failed to load FAISS index: %s", exc)
            self.index = None
            self.metadata.clear()
            return False

    def save(self) -> None:
        """Persist FAISS index and JSON metadata atomically."""
        if self.index is None:
            if self.index_path.exists():
                self.index_path.unlink()
            self.metadata.save(extra={"total_vectors": 0})
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.metadata.save(extra={"total_vectors": int(self.index.ntotal)})

    def add_chunks(self, chunks: Sequence[ChunkRecord]) -> int:
        """Embed and append new chunks to the FAISS index."""
        new_chunks = [c for c in chunks if c.chunk_id not in self.metadata.chunks_by_id]
        if not new_chunks:
            return 0

        vectors = self.embedding_provider.embed_texts([c.chunk_text for c in new_chunks])
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        if self.index is None:
            dim = int(vectors.shape[1])
            self.index = faiss.IndexFlatIP(dim)
        elif int(vectors.shape[1]) != self.index.d:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self.index.d}, got {vectors.shape[1]}."
            )

        self.index.add(vectors)
        self.metadata.add_chunks(new_chunks)
        self.save()
        return len(new_chunks)

    def rebuild(self, chunks: Sequence[ChunkRecord]) -> int:
        """Rebuild the entire FAISS index from scratch (e.g., after document deletion)."""
        self.metadata.clear()
        if not chunks:
            self.index = None
            if self.index_path.exists():
                self.index_path.unlink()
            if self.metadata.metadata_path.exists():
                self.metadata.metadata_path.unlink()
            return 0

        vectors = self.embedding_provider.embed_texts([c.chunk_text for c in chunks])
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        dim = int(vectors.shape[1])
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self.metadata.add_chunks(list(chunks))
        self.save()
        return len(chunks)

    def search(self, query: str, top_k: int = 15) -> list[tuple[ChunkRecord, float]]:
        """Search for the top-k most similar chunks by cosine similarity."""
        if self.index is None or self.index.ntotal == 0 or not query.strip():
            return []

        k = min(top_k, int(self.index.ntotal))
        query_vec = self.embedding_provider.embed_query(query)
        query_arr = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        scores, indices = self.index.search(query_arr, k)

        results: list[tuple[ChunkRecord, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            chunk = self.metadata.get_by_position(int(idx))
            if chunk is not None:
                results.append((chunk, float(score)))
        return results

