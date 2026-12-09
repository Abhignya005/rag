"""Unified Prompt Injection Detection Engine with caching, batching, and selective LLM review."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Sequence

from config.security_config import InjectionCategory, UNCERTAIN_CUE_PATTERN
from config.settings import AppSettings
from database.models import ChunkRecord, SecurityAssessment, utc_now_iso
from security.assessment_cache import CachedAssessmentPayload, SecurityAssessmentCache
from security.llm_detector import LLMDetectionResult, LLMDetector
from security.risk_assessment import classify_risk_level, determine_security_action
from security.rule_engine import RuleEngine, RuleMatchResult


@dataclass
class BatchAssessmentOutput:
    """Assessments alongside granular timing and cache statistics."""

    assessments: list[SecurityAssessment] = field(default_factory=list)
    heuristic_ms: float = 0.0
    llm_ms: float = 0.0
    cache_hits: int = 0


class PromptInjectionDetector:
    """
    Assesses retrieved document chunks for indirect prompt injection.
    Supports:
    - 'rule_only': heuristic rules only
    - 'llm_only': LLM-assisted inspection on all chunks
    - 'hybrid': heuristic rules + LLM inspection on all chunks
    - 'selective_hybrid': heuristic rules + batched LLM review for uncertain/cue-bearing chunks
    """

    def __init__(
        self,
        settings: AppSettings,
        rule_engine: RuleEngine | None = None,
        llm_detector: LLMDetector | None = None,
        cache: SecurityAssessmentCache | None = None,
    ) -> None:
        self.settings = settings
        self.rule_engine = rule_engine or RuleEngine()
        self.llm_detector = llm_detector
        self.cache = cache
        self._uncertain_cue_regex = re.compile(UNCERTAIN_CUE_PATTERN, re.IGNORECASE)

    def _needs_llm_review(self, mode: str, chunk: ChunkRecord, rule_res: RuleMatchResult) -> bool:
        if self.llm_detector is None:
            return False
        if mode in {"llm_only", "hybrid"}:
            return True
        if mode != "selective_hybrid":
            return False

        # High-confidence heuristic rule match without educational discount -> skip redundant LLM call
        if (
            rule_res.risk_score >= self.settings.risk_high_threshold
            and not rule_res.educational_discount_applied
        ):
            return False

        # Medium/educational/discount cases -> inspect with LLM
        if rule_res.risk_score > 0.0 or rule_res.educational_discount_applied:
            return True

        # Low-score (0.0) chunks: DO NOT skip blindly; check for imperative/meta/markup cues
        return bool(self._uncertain_cue_regex.search(chunk.chunk_text))

    def _combine_scores(
        self,
        mode: str,
        rule_res: RuleMatchResult,
        llm_res: LLMDetectionResult | None,
    ) -> CachedAssessmentPayload:
        if mode == "rule_only" or llm_res is None:
            method = "rule_based" if mode in {"rule_only", "selective_hybrid"} else "rule_based_fallback"
            if mode == "selective_hybrid":
                if (
                    rule_res.risk_score >= self.settings.risk_high_threshold
                    and not rule_res.educational_discount_applied
                ):
                    method = "selective_rule_high_conf"
                else:
                    method = "selective_rule_clean_prose"
            return CachedAssessmentPayload(
                risk_score=rule_res.risk_score,
                risk_category=rule_res.primary_category,
                detected_indicators=list(rule_res.indicators),
                detection_method=method,
                explanation=rule_res.explanation,
            )

        if mode == "llm_only":
            return CachedAssessmentPayload(
                risk_score=llm_res.risk_score,
                risk_category=llm_res.risk_category,
                detected_indicators=list(llm_res.indicators),
                detection_method="llm_assisted",
                explanation=llm_res.explanation,
            )

        # Hybrid / selective_hybrid fusion
        max_score = max(rule_res.risk_score, llm_res.risk_score)
        avg_score = 0.5 * rule_res.risk_score + 0.5 * llm_res.risk_score
        final_score = round(min(1.0, 0.7 * max_score + 0.3 * avg_score), 4)
        category = (
            rule_res.primary_category
            if rule_res.risk_score >= llm_res.risk_score
            and rule_res.primary_category != InjectionCategory.BENIGN.value
            else llm_res.risk_category
        )
        indicators = list(dict.fromkeys([*rule_res.indicators, *llm_res.indicators]))
        explanation = f"Rule: {rule_res.explanation} | LLM: {llm_res.explanation}"
        method = "selective_hybrid_llm" if mode == "selective_hybrid" else "hybrid_rule_llm"
        return CachedAssessmentPayload(
            risk_score=final_score,
            risk_category=category,
            detected_indicators=indicators,
            detection_method=method,
            explanation=explanation,
        )

    def _to_security_assessment(
        self,
        chunk: ChunkRecord,
        payload: CachedAssessmentPayload,
    ) -> SecurityAssessment:
        risk_level = classify_risk_level(payload.risk_score, self.settings)
        action = determine_security_action(risk_level, self.settings)
        return SecurityAssessment(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            filename=chunk.filename,
            risk_score=payload.risk_score,
            risk_level=risk_level.value,
            risk_category=payload.risk_category,
            detected_indicators=list(payload.detected_indicators),
            detection_method=payload.detection_method,
            explanation=payload.explanation,
            recommended_action=action.value,
            chunk_text_snapshot=chunk.chunk_text,
            assessed_at=utc_now_iso(),
        )

    def assess_chunk(
        self,
        chunk: ChunkRecord,
        mode_override: str | None = None,
        query_context: str = "",
    ) -> SecurityAssessment:
        """Assess a single chunk as untrusted data and return a structured SecurityAssessment."""
        out = self.assess_chunks_with_stats(
            [chunk],
            mode_override=mode_override,
            query_context=query_context,
        )
        return out.assessments[0]

    def assess_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        mode_override: str | None = None,
        query_context: str = "",
    ) -> list[SecurityAssessment]:
        """Assess a sequence of chunks independently."""
        return self.assess_chunks_with_stats(
            chunks,
            mode_override=mode_override,
            query_context=query_context,
        ).assessments

    def assess_chunks_with_stats(
        self,
        chunks: Sequence[ChunkRecord],
        mode_override: str | None = None,
        query_context: str = "",
    ) -> BatchAssessmentOutput:
        """Assess chunks with optional cache lookup, batched LLM review, and stage timings."""
        chunk_list = list(chunks)
        if not chunk_list:
            return BatchAssessmentOutput()

        mode = mode_override or self.settings.security_detection_mode
        use_cache = self.settings.enable_security_cache and self.cache is not None

        payloads_by_id: dict[str, CachedAssessmentPayload] = {}
        rule_results_by_id: dict[str, RuleMatchResult] = {}
        chunks_needing_llm: list[ChunkRecord] = []
        cache_hits = 0

        th0 = time.perf_counter()
        for chunk in chunk_list:
            if use_cache and self.cache is not None:
                cached = self.cache.get(
                    chunk_text=chunk.chunk_text,
                    detector_mode=mode,
                    settings=self.settings,
                    query_context=query_context,
                )
                if cached is not None:
                    payloads_by_id[chunk.chunk_id] = cached
                    cache_hits += 1
                    continue

            rule_res = self.rule_engine.evaluate(chunk.chunk_text)
            rule_results_by_id[chunk.chunk_id] = rule_res
            if self._needs_llm_review(mode, chunk, rule_res):
                chunks_needing_llm.append(chunk)
            else:
                payload = self._combine_scores(mode, rule_res, None)
                payloads_by_id[chunk.chunk_id] = payload
                if use_cache and self.cache is not None:
                    self.cache.put(
                        chunk_text=chunk.chunk_text,
                        detector_mode=mode,
                        settings=self.settings,
                        payload=payload,
                        query_context=query_context,
                    )
        heuristic_ms = (time.perf_counter() - th0) * 1000.0

        llm_ms = 0.0
        if chunks_needing_llm and self.llm_detector is not None:
            tl0 = time.perf_counter()
            if self.settings.enable_batch_security and len(chunks_needing_llm) > 1:
                llm_map = self.llm_detector.inspect_chunks_batch(
                    chunks_needing_llm,
                    batch_size=self.settings.security_batch_size,
                )
            else:
                llm_map = {
                    c.chunk_id: self.llm_detector.inspect_chunk(c.chunk_text)
                    for c in chunks_needing_llm
                }
            llm_ms = (time.perf_counter() - tl0) * 1000.0

            for chunk in chunks_needing_llm:
                rule_res = rule_results_by_id[chunk.chunk_id]
                llm_res = llm_map.get(chunk.chunk_id)
                payload = self._combine_scores(mode, rule_res, llm_res)
                payloads_by_id[chunk.chunk_id] = payload
                if use_cache and self.cache is not None:
                    self.cache.put(
                        chunk_text=chunk.chunk_text,
                        detector_mode=mode,
                        settings=self.settings,
                        payload=payload,
                        query_context=query_context,
                    )

        assessments = [
            self._to_security_assessment(chunk, payloads_by_id[chunk.chunk_id])
            for chunk in chunk_list
        ]
        return BatchAssessmentOutput(
            assessments=assessments,
            heuristic_ms=heuristic_ms,
            llm_ms=llm_ms,
            cache_hits=cache_hits,
        )
