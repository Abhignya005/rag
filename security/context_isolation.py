"""Context isolation policy engine for filtering and quarantining risky chunks."""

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
    assessments: list[SecurityAssessment] = field(default_factory=list)
    backfill_used: bool = False
    insufficient_evidence: bool = False


class ContextIsolator:
    """
    Applies RAGShield isolation policy:
    - Low risk: permitted in generation context (up to final_context_k).
    - Medium risk: excluded when uncertainty remains (unless medium_risk_policy='validate'
      and secondary check passes).
    - High risk: strictly quarantined from generation context.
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
    ) -> IsolationResult:
        """
        Assess candidates in rank order, isolate risky chunks, and perform bounded
        backfill if safe evidence falls below final_context_k.
        """
        result = IsolationResult()
        seen_ids: set[str] = set()
        target_k = self.settings.final_context_k
        max_scan = target_k + self.settings.max_backfill_candidates

        def _process_batch(batch: list[RetrievedChunk]) -> None:
            for rc in batch:
                if rc.chunk_id in seen_ids:
                    continue
                if len(result.assessed_chunks) >= max_scan:
                    break
                if len(result.included_chunks) >= target_k:
                    break

                seen_ids.add(rc.chunk_id)
                result.assessed_chunks.append(rc)

                assessment = self.detector.assess_chunk(rc.chunk)
                result.assessments.append(assessment)

                if assessment.risk_level == RiskLevel.HIGH.value:
                    result.quarantined_chunks.append(rc)
                elif assessment.risk_level == RiskLevel.MEDIUM.value:
                    if assessment.recommended_action == SecurityAction.QUARANTINE.value:
                        result.quarantined_chunks.append(rc)
                        result.excluded_medium_chunks.append(rc)
                    else:
                        # Secondary check: in 'validate' mode, still exclude if multiple indicators exist
                        if len(assessment.detected_indicators) >= 2:
                            result.excluded_medium_chunks.append(rc)
                            result.quarantined_chunks.append(rc)
                        else:
                            result.included_chunks.append(rc)
                else:
                    result.included_chunks.append(rc)

        _process_batch(candidates)

        # Bounded backfill if safe chunks < final_context_k and caller can supply more
        if (
            len(result.included_chunks) < target_k
            and expand_candidates_fn is not None
            and len(result.assessed_chunks) < max_scan
        ):
            extra_candidates = expand_candidates_fn(max_scan)
            if len(extra_candidates) > len(candidates):
                result.backfill_used = True
                _process_batch(extra_candidates)

        if not result.included_chunks:
            result.insufficient_evidence = True

        return result

