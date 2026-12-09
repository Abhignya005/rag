"""Unified Prompt Injection Detection Engine combining rule-based and LLM-assisted detection."""

from __future__ import annotations

from config.security_config import InjectionCategory
from config.settings import AppSettings
from database.models import ChunkRecord, SecurityAssessment, utc_now_iso
from security.llm_detector import LLMDetector
from security.risk_assessment import classify_risk_level, determine_security_action
from security.rule_engine import RuleEngine


class PromptInjectionDetector:
    """
    Assesses retrieved document chunks for indirect prompt injection.
    Supports 'rule_only', 'llm_only', and 'hybrid' modes.
    """

    def __init__(
        self,
        settings: AppSettings,
        rule_engine: RuleEngine | None = None,
        llm_detector: LLMDetector | None = None,
    ) -> None:
        self.settings = settings
        self.rule_engine = rule_engine or RuleEngine()
        self.llm_detector = llm_detector

    def assess_chunk(
        self,
        chunk: ChunkRecord,
        mode_override: str | None = None,
    ) -> SecurityAssessment:
        """Assess a single chunk as untrusted data and return a structured SecurityAssessment."""
        mode = mode_override or self.settings.security_detection_mode
        rule_res = self.rule_engine.evaluate(chunk.chunk_text)
        llm_res = None

        if mode in {"llm_only", "hybrid"} and self.llm_detector is not None:
            # In hybrid mode, invoke LLM detector either on all chunks or when available;
            # invoking on all candidates ensures catching paraphrased attacks missed by regex.
            llm_res = self.llm_detector.inspect_chunk(chunk.chunk_text)

        if mode == "rule_only" or llm_res is None:
            final_score = rule_res.risk_score
            category = rule_res.primary_category
            indicators = list(rule_res.indicators)
            explanation = rule_res.explanation
            method = "rule_based" if mode == "rule_only" else "rule_based_fallback"
        elif mode == "llm_only":
            final_score = llm_res.risk_score
            category = llm_res.risk_category
            indicators = list(llm_res.indicators)
            explanation = llm_res.explanation
            method = "llm_assisted"
        else:
            # Hybrid fusion: take conservative weighted blend prioritizing clear detections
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
            method = "hybrid_rule_llm"

        risk_level = classify_risk_level(final_score, self.settings)
        action = determine_security_action(risk_level, self.settings)

        return SecurityAssessment(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            filename=chunk.filename,
            risk_score=final_score,
            risk_level=risk_level.value,
            risk_category=category,
            detected_indicators=indicators,
            detection_method=method,
            explanation=explanation,
            recommended_action=action.value,
            chunk_text_snapshot=chunk.chunk_text,
            assessed_at=utc_now_iso(),
        )

    def assess_chunks(
        self,
        chunks: list[ChunkRecord],
        mode_override: str | None = None,
    ) -> list[SecurityAssessment]:
        """Assess a sequence of chunks independently."""
        return [self.assess_chunk(c, mode_override=mode_override) for c in chunks]

