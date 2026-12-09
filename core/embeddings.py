"""Cached embedding generation using Sentence Transformers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

logger = logging.getLogger("ragshield.embeddings")


class ModelLoadError(RuntimeError):
    """Raised when an embedding or reranker model cannot be loaded."""


class EmbeddingProvider(Protocol):
    """Interface for normalized dense text embedding providers."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str):
    """Cache SentenceTransformer instances across requests and pipeline runs."""
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", model_name)
        return SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load embedding model '{model_name}'. "
            f"Ensure network access for initial download or cached weights ({exc})."
        ) from exc


class SentenceTransformerEmbeddings:
    """Generates L2-normalized float32 embeddings using Sentence Transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._model = _load_sentence_transformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._get_model()
        dim = model.get_sentence_embedding_dimension()
        return int(dim) if dim is not None else 384

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vectors = self.embed_texts([query])
        return vectors[0]

