"""Deterministic cache for chunk-level security assessments with strict key invalidation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from config.security_config import LLM_INSPECTION_PROMPT_VERSION, SECURITY_RULE_VERSION
from config.settings import AppSettings
from database.db_manager import DatabaseManager


@dataclass(frozen=True)
class CachedAssessmentPayload:
    """Cached raw security assessment prior to threshold risk-level classification."""

    risk_score: float
    risk_category: str
    detected_indicators: list[str]
    detection_method: str
    explanation: str


def compute_chunk_content_hash(chunk_text: str) -> str:
    """Compute SHA-256 hash of exact chunk text."""
    return hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()


def build_assessment_cache_key(
    chunk_text: str,
    detector_mode: str,
    settings: AppSettings,
    query_context: str = "",
) -> tuple[str, str]:
    """
    Build a deterministic SHA-256 cache key over:
    - chunk content hash
    - detector mode & rule/prompt versions
    - detector model version (including mock vs live flag)
    - query context hash (if any query-dependent inspection signal is provided)
    Returns (cache_key, chunk_content_hash).
    """
    content_hash = compute_chunk_content_hash(chunk_text)
    model_version = (
        "mock-ragshield-simulator"
        if settings.use_mock_llm
        else f"live:{settings.gemini_model}"
    )
    query_hash = (
        hashlib.sha256(query_context.strip().encode("utf-8")).hexdigest()
        if query_context and query_context.strip()
        else "query_independent"
    )
    key_material = json.dumps(
        {
            "content_hash": content_hash,
            "detector_mode": detector_mode,
            "rule_version": SECURITY_RULE_VERSION,
            "model_version": model_version,
            "prompt_version": LLM_INSPECTION_PROMPT_VERSION,
            "query_hash": query_hash,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    return cache_key, content_hash


class SecurityAssessmentCache:
    """Two-tier (in-memory + optional SQLite) cache for security assessments."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self.db = db_manager
        self._memory: dict[str, CachedAssessmentPayload] = {}

    def get(
        self,
        chunk_text: str,
        detector_mode: str,
        settings: AppSettings,
        query_context: str = "",
    ) -> CachedAssessmentPayload | None:
        cache_key, _ = build_assessment_cache_key(
            chunk_text=chunk_text,
            detector_mode=detector_mode,
            settings=settings,
            query_context=query_context,
        )
        if cache_key in self._memory:
            return self._memory[cache_key]
        if self.db is not None:
            row = self.db.get_cached_assessment(cache_key)
            if row is not None:
                payload = CachedAssessmentPayload(
                    risk_score=float(row["risk_score"]),
                    risk_category=str(row["risk_category"]),
                    detected_indicators=list(row["detected_indicators"]),
                    detection_method=str(row["detection_method"]),
                    explanation=str(row["explanation"]),
                )
                self._memory[cache_key] = payload
                return payload
        return None

    def put(
        self,
        chunk_text: str,
        detector_mode: str,
        settings: AppSettings,
        payload: CachedAssessmentPayload,
        query_context: str = "",
    ) -> None:
        cache_key, content_hash = build_assessment_cache_key(
            chunk_text=chunk_text,
            detector_mode=detector_mode,
            settings=settings,
            query_context=query_context,
        )
        self._memory[cache_key] = payload
        if self.db is not None:
            model_version = (
                "mock-ragshield-simulator"
                if settings.use_mock_llm
                else f"live:{settings.gemini_model}"
            )
            self.db.put_cached_assessment(
                cache_key=cache_key,
                chunk_content_hash=content_hash,
                detector_mode=detector_mode,
                rule_version=SECURITY_RULE_VERSION,
                model_version=model_version,
                prompt_version=LLM_INSPECTION_PROMPT_VERSION,
                risk_score=payload.risk_score,
                risk_category=payload.risk_category,
                detected_indicators=payload.detected_indicators,
                detection_method=payload.detection_method,
                explanation=payload.explanation,
            )

    def clear(self) -> None:
        self._memory.clear()
        if self.db is not None:
            self.db.clear_security_cache()

