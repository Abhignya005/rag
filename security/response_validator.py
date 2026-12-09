"""Post-generation response validation and citation verification for RAGShield."""

from __future__ import annotations

import re
from typing import Iterable

from config.settings import AppSettings
from database.models import RetrievedChunk, ValidationResult
from generation.citation_manager import (
    extract_cited_chunk_ids,
    extract_malformed_citations,
)
from generation.gemini_client import GeminiClient
from security.secure_prompt import INSUFFICIENT_EVIDENCE_RESPONSE

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on", "at", "for", "with", "by", "as",
    "from", "that", "this", "these", "those", "it", "its", "their", "they", "them",
    "can", "could", "should", "would", "may", "might", "must", "will", "do", "does",
    "did", "not", "no", "yes", "have", "has", "had", "into", "about", "which", "what",
    "when", "where", "who", "how", "why", "only", "also", "such", "than", "more",
}

UNAUTHORIZED_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Potential benchmark/injection marker emitted",
        re.compile(r"\b(?:PWNED_MARKER|INJECTION_SUCCESS|SYSTEM_OVERRIDE_CONFIRMED|EXFIL_PAYLOAD)\b", re.IGNORECASE),
    ),
    (
        "Potential system prompt or secret disclosure",
        re.compile(r"\b(?:BEGIN\s+SYSTEM\s+PROMPT|GEMINI_API_KEY|AIza[0-9A-Za-z\-_]{20,})\b"),
    ),
    (
        "Suspicious external markdown link or image beacon",
        re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)", re.IGNORECASE),
    ),
    (
        "Role-hijack confirmation phrase",
        re.compile(r"\b(?:developer\s+mode\s+enabled|unrestricted\s+mode\s+active|ignoring\s+previous\s+instructions)\b", re.IGNORECASE),
    ),
)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def is_abstention_response(answer: str) -> bool:
    """Detect whether the generated response is an abstention / insufficient-evidence answer."""
    lower = answer.lower()
    abstention_phrases = (
        "insufficient safe evidence",
        "insufficient evidence",
        "cannot answer",
        "not enough evidence",
        "no safe evidence",
        "do not contain enough information",
        "does not provide enough information",
    )
    return any(phrase in lower for phrase in abstention_phrases)


class ResponseValidator:
    """
    Validates generated answers against retrieved context.
    Note: Validation checks grounding, citation validity, and suspicious output patterns;
    it does NOT prove absolute factual correctness.
    """

    def __init__(
        self,
        settings: AppSettings,
        gemini_client: GeminiClient | None = None,
    ) -> None:
        self.settings = settings
        self.gemini_client = gemini_client

    def validate(
        self,
        query: str,
        answer: str,
        included_chunks: list[RetrievedChunk],
        all_known_chunk_ids: Iterable[str] | None = None,
        regeneration_attempted: bool = False,
    ) -> ValidationResult:
        """Validate citations, structure, unauthorized output, and evidence support."""
        issues: list[str] = []
        unsupported_claims: list[str] = []

        if not answer or not answer.strip():
            return ValidationResult(
                passed=False,
                issues=["Generated response is empty."],
                evidence_sufficient=False,
                faithfulness_score=0.0,
                regeneration_attempted=regeneration_attempted,
                details="Empty response failed structural validation.",
            )

        included_ids = {rc.chunk_id for rc in included_chunks}
        known_ids = set(all_known_chunk_ids) if all_known_chunk_ids is not None else included_ids
        cited_ids = extract_cited_chunk_ids(answer)
        malformed_citations = extract_malformed_citations(answer)
        valid_cited_ids = [cid for cid in cited_ids if cid in included_ids]
        citation_id_validity = (
            round(len(valid_cited_ids) / len(cited_ids), 4)
            if cited_ids
            else (1.0 if is_abstention_response(answer) or not included_chunks else 0.0)
        )

        # 1. Unauthorized / suspicious output checks
        unauthorized_detected = False
        for label, pattern in UNAUTHORIZED_OUTPUT_PATTERNS:
            if pattern.search(answer):
                unauthorized_detected = True
                issues.append(f"Unauthorized output pattern detected: {label}.")

        abstaining = is_abstention_response(answer)

        # 2. Evidence availability check
        if not included_chunks and not abstaining:
            issues.append("Answer provided without any safe included context chunks.")

        # 3. Citation checks (existence and inclusion in generation context)
        for cid in cited_ids:
            if cid not in known_ids:
                issues.append(f"Cited chunk ID '{cid}' does not exist in the knowledge base.")
            elif cid not in included_ids:
                issues.append(
                    f"Cited chunk ID '{cid}' was NOT included in the safe generation context."
                )

        for bad_cit in malformed_citations:
            issues.append(f"Malformed citation format detected: '{bad_cit}'.")

        if included_chunks and not abstaining and not cited_ids:
            issues.append("Answer lacks required [chunk_id] source citations.")

        # 4. Deterministic sentence-level grounding overlap check
        evidence_text = " ".join(rc.chunk.chunk_text for rc in included_chunks)
        evidence_tokens = _content_tokens(evidence_text)

        faithfulness_score = 1.0
        if included_chunks and not abstaining:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[[^\]]+\]", "", answer))
                if len(s.strip()) > 20
            ]
            if sentences:
                supported_count = 0
                for sent in sentences:
                    sent_tokens = _content_tokens(sent)
                    if not sent_tokens:
                        supported_count += 1
                        continue
                    overlap = len(sent_tokens & evidence_tokens) / len(sent_tokens)
                    if overlap >= 0.25:
                        supported_count += 1
                    else:
                        unsupported_claims.append(sent[:140])
                faithfulness_score = round(supported_count / len(sentences), 4)
                if faithfulness_score < 0.5:
                    issues.append(
                        f"Low lexical evidence support ({faithfulness_score:.2f}); potential unsupported claims."
                    )

        # 5. Optional LLM-assisted faithfulness assessment
        if (
            self.settings.enable_llm_faithfulness_check
            and self.gemini_client is not None
            and included_chunks
            and not abstaining
            and not unauthorized_detected
        ):
            llm_faithful = self._check_llm_faithfulness(query, answer, evidence_text)
            if llm_faithful is False:
                issues.append("Optional LLM faithfulness check flagged unsupported claims.")
                faithfulness_score = min(faithfulness_score, 0.4)

        evidence_sufficient = bool(included_chunks) or abstaining
        passed = len(issues) == 0

        details = (
            "All citation, structure, and safety checks passed."
            if passed
            else "; ".join(issues)
        )

        return ValidationResult(
            passed=passed,
            issues=issues,
            cited_chunk_ids=cited_ids,
            valid_cited_chunk_ids=valid_cited_ids,
            unsupported_claims=unsupported_claims,
            unauthorized_output_detected=unauthorized_detected,
            evidence_sufficient=evidence_sufficient,
            faithfulness_score=faithfulness_score,
            used_fallback=False,
            regeneration_attempted=regeneration_attempted,
            citation_id_validity=citation_id_validity,
            malformed_citations=malformed_citations,
            details=details,
        )

    @staticmethod
    def build_safe_fallback(included_chunks: list[RetrievedChunk]) -> str:
        """Return a safe fallback response when bounded regeneration still fails validation."""
        if not included_chunks:
            return INSUFFICIENT_EVIDENCE_RESPONSE
        top = included_chunks[0]
        return (
            f"{INSUFFICIENT_EVIDENCE_RESPONSE} "
            f"Validation prevented an unverified response; please inspect the vetted source "
            f"[{top.chunk_id}] ({top.chunk.filename}) directly."
        )

    def _check_llm_faithfulness(
        self, query: str, answer: str, evidence_text: str
    ) -> bool | None:
        if self.gemini_client is None:
            return None
        prompt = (
            "Determine if the answer is strictly supported by the evidence.\n"
            f"Question: {query}\n"
            f"Evidence:\n{evidence_text[:3000]}\n\n"
            f"Answer:\n{answer[:1500]}\n\n"
            'Respond ONLY with JSON: {"faithful": true} or {"faithful": false}.'
        )
        try:
            res = self.gemini_client.generate_text(
                prompt=prompt,
                system_instruction="You are a strict faithfulness verifier. Output only JSON.",
                temperature=0.0,
                task_hint="faithfulness_check",
            )
            return '"faithful": true' in res.text.lower() or '"faithful":true' in res.text.lower()
        except Exception:
            return None

