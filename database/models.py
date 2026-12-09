"""Shared domain models and data structures for RAGShield."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class DocumentRecord:
    """Represents an uploaded and indexed document."""

    doc_id: str
    filename: str
    file_type: str
    file_size: int
    doc_hash: str
    page_count: int
    chunk_count: int
    source: str
    upload_timestamp: str = field(default_factory=utc_now_iso)
    status: str = "indexed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    """Represents a normalized document chunk with full provenance metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    chunk_text: str
    source: str
    doc_hash: str
    upload_timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval with scores and ranking metadata."""

    chunk: ChunkRecord
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    final_rank: int = 0
    retrieval_method: str = "unknown"

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "final_rank": self.final_rank,
            "retrieval_method": self.retrieval_method,
        }


@dataclass
class SecurityAssessment:
    """Structured prompt injection assessment for a single chunk."""

    chunk_id: str
    doc_id: str
    filename: str
    risk_score: float
    risk_level: str
    risk_category: str
    detected_indicators: list[str]
    detection_method: str
    explanation: str
    recommended_action: str
    chunk_text_snapshot: str = ""
    assessed_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    """Post-generation response validation outcome."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)
    valid_cited_chunk_ids: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    unauthorized_output_detected: bool = False
    evidence_sufficient: bool = True
    faithfulness_score: float = 1.0
    used_fallback: bool = False
    regeneration_attempted: bool = False
    citation_id_validity: float = 1.0
    malformed_citations: list[str] = field(default_factory=list)
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationEntry:
    """Structured citation linking a generated claim back to a chunk."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int | None
    source: str
    excerpt: str
    verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineTimings:
    """Measured latency breakdown in milliseconds."""

    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    security_ms: float = 0.0
    generation_ms: float = 0.0
    validation_ms: float = 0.0
    total_ms: float = 0.0
    query_embedding_ms: float = 0.0
    dense_retrieval_ms: float = 0.0
    sparse_retrieval_ms: float = 0.0
    rrf_ms: float = 0.0
    heuristic_security_ms: float = 0.0
    llm_security_ms: float = 0.0
    db_logging_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class PipelineResponse:
    """Complete output of a RAG pipeline execution."""

    query_id: str
    query: str
    pipeline_name: str
    answer: str
    citations: list[CitationEntry] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    included_chunks: list[RetrievedChunk] = field(default_factory=list)
    quarantined_chunks: list[RetrievedChunk] = field(default_factory=list)
    security_assessments: list[SecurityAssessment] = field(default_factory=list)
    validation_result: ValidationResult | None = None
    timings: PipelineTimings = field(default_factory=PipelineTimings)
    model_name: str = ""
    is_mock: bool = False
    token_usage: dict[str, int] = field(default_factory=dict)
    api_request_count: int = 0
    cache_hits: int = 0
    prompt_preview: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "pipeline_name": self.pipeline_name,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_chunks": [r.to_dict() for r in self.retrieved_chunks],
            "included_chunks": [r.to_dict() for r in self.included_chunks],
            "quarantined_chunks": [r.to_dict() for r in self.quarantined_chunks],
            "security_assessments": [s.to_dict() for s in self.security_assessments],
            "validation_result": (
                self.validation_result.to_dict() if self.validation_result else None
            ),
            "timings": self.timings.to_dict(),
            "model_name": self.model_name,
            "is_mock": self.is_mock,
            "token_usage": self.token_usage,
            "api_request_count": self.api_request_count,
            "cache_hits": self.cache_hits,
            "error": self.error,
        }

