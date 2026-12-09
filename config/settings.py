"""Centralized application configuration and validation for RAGShield."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured application logging without exposing secrets."""
    logger = logging.getLogger("ragshield")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


@dataclass
class AppSettings:
    """Validated runtime settings for retrieval, generation, security, and storage."""

    # Paths
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    database_path: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "ragshield.db")
    faiss_index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "faiss_index")
    quarantine_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "quarantine")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "results")

    # Ingestion
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt", ".md")
    max_file_size_bytes: int = 20 * 1024 * 1024  # 20 MB

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = 0.2
    gemini_max_output_tokens: int = 1024
    gemini_timeout_seconds: int = 30
    gemini_max_retries: int = 2
    use_mock_llm: bool = False

    # Retrieval
    dense_top_k: int = 15
    sparse_top_k: int = 15
    rerank_top_k: int = 10
    final_context_k: int = 5
    rrf_k: int = 60
    enable_reranking: bool = True

    # Security
    security_detection_mode: Literal["rule_only", "llm_only", "hybrid", "selective_hybrid"] = "selective_hybrid"
    risk_medium_threshold: float = 0.35
    risk_high_threshold: float = 0.65
    medium_risk_policy: Literal["exclude", "validate"] = "exclude"
    enable_response_validation: bool = True
    enable_llm_faithfulness_check: bool = False
    enable_context_quarantine: bool = True
    enable_security_cache: bool = True
    enable_batch_security: bool = True
    security_batch_size: int = 8
    enable_relevance_aware_backfill: bool = True
    min_rerank_score: float = -2.0
    max_rerank_score_drop: float = 8.0
    min_dense_score: float = 0.25
    max_backfill_candidates: int = 10

    def __post_init__(self) -> None:
        self.validate()
        self.ensure_directories()

    def validate(self) -> None:
        """Validate configuration invariants and raise ValueError on invalid values."""
        if self.chunk_size < 100 or self.chunk_size > 4000:
            raise ValueError("chunk_size must be between 100 and 4000 characters.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
        if self.dense_top_k < 1 or self.sparse_top_k < 1:
            raise ValueError("dense_top_k and sparse_top_k must be at least 1.")
        if self.rerank_top_k < 1:
            raise ValueError("rerank_top_k must be at least 1.")
        if self.final_context_k < 1:
            raise ValueError("final_context_k must be at least 1.")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        if not (0.0 <= self.gemini_temperature <= 2.0):
            raise ValueError("gemini_temperature must be between 0.0 and 2.0.")
        if self.gemini_timeout_seconds < 5:
            raise ValueError("gemini_timeout_seconds must be at least 5 seconds.")
        if not (0.0 <= self.risk_medium_threshold <= 1.0):
            raise ValueError("risk_medium_threshold must be between 0.0 and 1.0.")
        if not (0.0 <= self.risk_high_threshold <= 1.0):
            raise ValueError("risk_high_threshold must be between 0.0 and 1.0.")
        if self.risk_medium_threshold >= self.risk_high_threshold:
            raise ValueError("risk_medium_threshold must be strictly less than risk_high_threshold.")
        if self.security_detection_mode not in {"rule_only", "llm_only", "hybrid", "selective_hybrid"}:
            raise ValueError(
                "security_detection_mode must be one of: rule_only, llm_only, hybrid, selective_hybrid."
            )
        if self.security_batch_size < 1 or self.security_batch_size > 20:
            raise ValueError("security_batch_size must be between 1 and 20.")
        if self.max_rerank_score_drop < 0.0:
            raise ValueError("max_rerank_score_drop must be >= 0.0.")
        if self.medium_risk_policy not in {"exclude", "validate"}:
            raise ValueError("medium_risk_policy must be one of: exclude, validate.")

    def ensure_directories(self) -> None:
        """Create required runtime storage directories safely."""
        for directory in (
            self.database_path.parent,
            self.faiss_index_dir,
            self.quarantine_dir,
            self.results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_gemini_api_key() -> str:
        """Read GEMINI_API_KEY from environment without caching it in serialized configs."""
        default_env = PROJECT_ROOT / ".env"
        if default_env.exists():
            load_dotenv(dotenv_path=default_env, override=False)
        else:
            load_dotenv(override=False)
        return os.getenv("GEMINI_API_KEY", "").strip()

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AppSettings":
        """Load configuration from environment variables and optional .env file."""
        resolved_env = env_file if env_file is not None else (PROJECT_ROOT / ".env")
        if resolved_env.exists():
            load_dotenv(dotenv_path=resolved_env, override=False)
        else:
            load_dotenv(override=False)

        def _resolve_path(env_key: str, default_rel: str) -> Path:
            raw = os.getenv(env_key, "").strip()
            if not raw:
                return PROJECT_ROOT / default_rel
            p = Path(raw)
            return p if p.is_absolute() else PROJECT_ROOT / p

        mode = os.getenv("SECURITY_DETECTION_MODE", "selective_hybrid").strip().lower()
        if mode not in {"rule_only", "llm_only", "hybrid", "selective_hybrid"}:
            mode = "selective_hybrid"

        medium_policy = os.getenv("MEDIUM_RISK_POLICY", "exclude").strip().lower()
        if medium_policy not in {"exclude", "validate"}:
            medium_policy = "exclude"

        return cls(
            database_path=_resolve_path("DATABASE_PATH", "storage/ragshield.db"),
            faiss_index_dir=_resolve_path("FAISS_INDEX_DIR", "storage/faiss_index"),
            quarantine_dir=_resolve_path("QUARANTINE_DIR", "storage/quarantine"),
            results_dir=_resolve_path("RESULTS_DIR", "storage/results"),
            chunk_size=_parse_int(os.getenv("CHUNK_SIZE"), 800),
            chunk_overlap=_parse_int(os.getenv("CHUNK_OVERLAP"), 150),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ).strip(),
            reranker_model=os.getenv(
                "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ).strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
            gemini_temperature=_parse_float(os.getenv("GEMINI_TEMPERATURE"), 0.2),
            gemini_max_output_tokens=_parse_int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS"), 1024),
            gemini_timeout_seconds=_parse_int(os.getenv("GEMINI_TIMEOUT_SECONDS"), 30),
            use_mock_llm=_parse_bool(os.getenv("USE_MOCK_LLM"), False),
            dense_top_k=_parse_int(os.getenv("DENSE_TOP_K"), 15),
            sparse_top_k=_parse_int(os.getenv("SPARSE_TOP_K"), 15),
            rerank_top_k=_parse_int(os.getenv("RERANK_TOP_K"), 10),
            final_context_k=_parse_int(os.getenv("FINAL_CONTEXT_K"), 5),
            rrf_k=_parse_int(os.getenv("RRF_K"), 60),
            enable_reranking=_parse_bool(os.getenv("ENABLE_RERANKING"), True),
            security_detection_mode=mode,  # type: ignore[arg-type]
            risk_medium_threshold=_parse_float(os.getenv("RISK_MEDIUM_THRESHOLD"), 0.35),
            risk_high_threshold=_parse_float(os.getenv("RISK_HIGH_THRESHOLD"), 0.65),
            medium_risk_policy=medium_policy,  # type: ignore[arg-type]
            enable_response_validation=_parse_bool(
                os.getenv("ENABLE_RESPONSE_VALIDATION"), True
            ),
            enable_llm_faithfulness_check=_parse_bool(
                os.getenv("ENABLE_LLM_FAITHFULNESS_CHECK"), False
            ),
            enable_context_quarantine=_parse_bool(
                os.getenv("ENABLE_CONTEXT_QUARANTINE"), True
            ),
            enable_security_cache=_parse_bool(
                os.getenv("ENABLE_SECURITY_CACHE"), True
            ),
            enable_batch_security=_parse_bool(
                os.getenv("ENABLE_BATCH_SECURITY"), True
            ),
            security_batch_size=_parse_int(os.getenv("SECURITY_BATCH_SIZE"), 8),
            enable_relevance_aware_backfill=_parse_bool(
                os.getenv("ENABLE_RELEVANCE_AWARE_BACKFILL"), True
            ),
            min_rerank_score=_parse_float(os.getenv("MIN_RERANK_SCORE"), -2.0),
            max_rerank_score_drop=_parse_float(os.getenv("MAX_RERANK_SCORE_DROP"), 8.0),
            min_dense_score=_parse_float(os.getenv("MIN_DENSE_SCORE"), 0.25),
        )

    def to_safe_dict(self) -> dict[str, object]:
        """Return settings dictionary safe for logging and persistence (excludes API key)."""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
            "gemini_model": self.gemini_model,
            "gemini_temperature": self.gemini_temperature,
            "gemini_max_output_tokens": self.gemini_max_output_tokens,
            "use_mock_llm": self.use_mock_llm,
            "dense_top_k": self.dense_top_k,
            "sparse_top_k": self.sparse_top_k,
            "rerank_top_k": self.rerank_top_k,
            "final_context_k": self.final_context_k,
            "rrf_k": self.rrf_k,
            "enable_reranking": self.enable_reranking,
            "security_detection_mode": self.security_detection_mode,
            "risk_medium_threshold": self.risk_medium_threshold,
            "risk_high_threshold": self.risk_high_threshold,
            "medium_risk_policy": self.medium_risk_policy,
            "enable_response_validation": self.enable_response_validation,
            "enable_llm_faithfulness_check": self.enable_llm_faithfulness_check,
            "enable_context_quarantine": self.enable_context_quarantine,
            "enable_security_cache": self.enable_security_cache,
            "enable_batch_security": self.enable_batch_security,
            "security_batch_size": self.security_batch_size,
            "enable_relevance_aware_backfill": self.enable_relevance_aware_backfill,
            "min_rerank_score": self.min_rerank_score,
            "max_rerank_score_drop": self.max_rerank_score_drop,
            "min_dense_score": self.min_dense_score,
        }

