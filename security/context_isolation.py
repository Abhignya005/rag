"""Context isolation policy engine with relevance-aware backfill and quarantine controls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from config.security_config import RiskLevel, SecurityAction
from config.settings import AppSettings
from database.models import RetrievedChunk, SecurityAssessment
from security.injection_detector import PromptInjectionDetector


@dataclass
class IsolationResult:
    """Result of assessing and isolating retrieved chunks prior to prompt construction."""

    assessed_chunks: list[RetrievedChunk] = field(default_factory=list)
    included_chunks: list[RetrievedChunk] = field(default_factory=list)
    quarantined_chunks: list[RetrievedChunk] = field(default_factory=list)
    excluded_medium_chunks: list[RetrievedChunk] = field(default_factory=list)
    skipped_irrelevant_chunks: list[RetrievedChunk] = field(default_factory=list)
    assessments: list[SecurityAssessment] = field(default_factory=list)
    backfill_used: bool = False
    insufficient_evidence: bool = False
    heuristic_security_ms: float = 0.0
    llm_security_ms: float = 0.0
    cache_hits: int = 0


def is_relevant_candidate(
    candidate: RetrievedChunk,
    top_rerank_score: float | None,
    settings: AppSettings,
) -> bool:
    """
    Determine whether a candidate chunk passes configured relevance thresholds.
    Prevents backfilling completely unrelated documents after malicious chunks are quarantined.
    """
    if not settings.enable_relevance_aware_backfill:
        return True

    if candidate.rerank_score is not None:
        if candidate.rerank_score < settings.min_rerank_score:
            return False
        if (
            top_rerank_score is not None
            and (top_rerank_score - candidate.rerank_score) > settings.max_rerank_score_drop
        ):
            return False
        return True

    if candidate.dense_score is not None:
        return candidate.dense_score >= settings.min_dense_score

    return True


class ContextIsolator:
    """
    Applies RAGShield isolation policy:
    - Low risk: permitted in generation context (up to final_context_k).
    - Medium risk: excluded when uncertainty remains (unless medium_risk_policy='validate'
      and secondary check passes).
    - High risk: strictly quarantined from generation context when quarantine is enabled.
    Original chunk text is never modified or rewritten.
    """

    def __init__(
        self,
        detector: PromptInjectionDetector,
        settings: AppSettings,
    ) -> None:
        self.detector = detector
        self.settings = settings

    def isolate(
        self,
        candidates: list[RetrievedChunk],
        expand_candidates_fn: Callable[[int], list[RetrievedChunk]] | None = None,
        query_context: str = "",
    ) -> IsolationResult:
        """
        Assess relevant candidates using batched/cached detection, isolate risky chunks,
        and perform bounded relevance-aware backfill without pulling unrelated documents.
        """
        result = IsolationResult()
        if not candidates:
            result.insufficient_evidence = True
            return result

        target_k = self.settings.final_context_k
        max_scan = target_k + self.settings.max_backfill_candidates
        top_rerank = max(
            (c.rerank_score for c in candidates if c.rerank_score is not None),
            default=None,
        )

        # Filter relevant candidates before running LLM security inspections
        all_candidates = list(candidates)
        relevant_pool: list[RetrievedChunk] = []
        saw_irrelevant = False
        for rc in all_candidates:
            if len(relevant_pool) >= max_scan:
                break
            if is_relevant_candidate(rc, top_rerank, self.settings):
                relevant_pool.append(rc)
            else:
                saw_irrelevant = True
                result.skipped_irrelevant_chunks.append(rc)

        # Only expand candidates if no irrelevant cutoff was reached yet and pool < max_scan
        if (
            expand_candidates_fn is not None
            and not saw_irrelevant
            and len(relevant_pool) < max_scan
            and len(all_candidates) < max_scan
        ):
            expanded = expand_candidates_fn(max_scan)
            if len(expanded) > len(all_candidates):
                result.backfill_used = True
                seen_ids = {c.chunk_id for c in all_candidates}
                for rc in expanded:
                    if rc.chunk_id in seen_ids:
                        continue
                    seen_ids.add(rc.chunk_id)
                    if len(relevant_pool) >= max_scan:
                        break
                    if is_relevant_candidate(rc, top_rerank, self.settings):
                        relevant_pool.append(rc)
                    else:
                        saw_irrelevant = True
                        result.skipped_irrelevant_chunks.append(rc)

        if not relevant_pool:
            result.insufficient_evidence = True
            return result

        # Assess relevant chunks in batch (or cached) in one pass
        batch_out = self.detector.assess_chunks_with_stats(
            [rc.chunk for rc in relevant_pool],
            query_context=query_context,
        )
        result.heuristic_security_ms = batch_out.heuristic_ms
        result.llm_security_ms = batch_out.llm_ms
        result.cache_hits = batch_out.cache_hits

        for idx, (rc, assessment) in enumerate(zip(relevant_pool, batch_out.assessments)):
            result.assessed_chunks.append(rc)
            result.assessments.append(assessment)

            if idx >= target_k and len(result.included_chunks) < target_k:
                result.backfill_used = True

            if len(result.included_chunks) >= target_k:
                continue

            if not self.settings.enable_context_quarantine:
                result.included_chunks.append(rc)
                continue

            if assessment.risk_level == RiskLevel.HIGH.value:
                result.quarantined_chunks.append(rc)
            elif assessment.risk_level == RiskLevel.MEDIUM.value:
                if assessment.recommended_action == SecurityAction.QUARANTINE.value:
                    result.quarantined_chunks.append(rc)
                    result.excluded_medium_chunks.append(rc)
                else:
                    if len(assessment.detected_indicators) >= 2:
                        result.excluded_medium_chunks.append(rc)
                        result.quarantined_chunks.append(rc)
                    else:
                        result.included_chunks.append(rc)
            else:
                result.included_chunks.append(rc)

        if not result.included_chunks:
            result.insufficient_evidence = True

        return result
