"""Robust citation extraction and source verification utilities."""

from __future__ import annotations

import re
from typing import Iterable

from database.models import CitationEntry, RetrievedChunk

# Matches any valid chunk ID (supports single, multi-ID comma/semicolon brackets, etc.)
VALID_CHUNK_ID_RE = re.compile(r"\b(doc_[A-Za-z0-9]+_c\d+)\b")
BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
CITATION_LIKE_BRACKET_RE = re.compile(
    r"^(?:\s*(?:sources?|chunks?|refs?|citations?)[:\s]+)?(?:doc_|chunk[_\s#:-]*\d+|source[_\s#:-]*\d+)",
    re.IGNORECASE,
)
MALFORMED_DOC_TOKEN_RE = re.compile(r"\bdoc_[A-Za-z0-9_]+\b")


def extract_cited_chunk_ids(answer_text: str) -> list[str]:
    """
    Extract unique valid-format chunk IDs from bracketed citations in order of appearance.
    Supports:
    - Single citations: [doc_226c363de86c_c0000]
    - Multiple separate citations: [doc_a_c0000] [doc_b_c0001]
    - Multiple IDs within one bracket: [doc_226c363de86c_c0000, doc_2fdcfb8a0f76_c0000]
    - Semicolon or whitespace separated IDs and 'Source:' prefixes
    """
    if not answer_text:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for group_match in BRACKET_GROUP_RE.finditer(answer_text):
        inner = group_match.group(1)
        for cid_match in VALID_CHUNK_ID_RE.finditer(inner):
            cid = cid_match.group(1)
            if cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def extract_malformed_citations(answer_text: str) -> list[str]:
    """
    Identify malformed citation brackets or invalid doc_* IDs (e.g., [doc_bad], [Source 1],
    [chunk_2]) while ignoring regular non-citation prose brackets.
    """
    if not answer_text:
        return []
    malformed: list[str] = []
    seen: set[str] = set()
    for group_match in BRACKET_GROUP_RE.finditer(answer_text):
        inner = group_match.group(1).strip()
        valid_ids = VALID_CHUNK_ID_RE.findall(inner)
        doc_tokens = MALFORMED_DOC_TOKEN_RE.findall(inner)

        # Any doc_* token inside brackets that does not conform to doc_<hex/alnum>_c<digits>
        bad_doc_tokens = [tok for tok in doc_tokens if not VALID_CHUNK_ID_RE.fullmatch(tok)]
        for bad in bad_doc_tokens:
            if bad not in seen:
                seen.add(bad)
                malformed.append(bad)

        # Bracket looks like a citation (e.g., [Source 1], [chunk_0]) yet contains zero valid chunk IDs
        if not valid_ids and CITATION_LIKE_BRACKET_RE.search(inner):
            bracket_repr = f"[{inner}]"
            if bracket_repr not in seen:
                seen.add(bracket_repr)
                malformed.append(bracket_repr)

    return malformed


def build_citations(
    answer_text: str,
    included_chunks: list[RetrievedChunk],
    all_known_chunk_ids: Iterable[str] | None = None,
) -> list[CitationEntry]:
    """
    Map extracted chunk IDs back to verified chunk metadata.
    Marks verified=True ONLY if the cited chunk was actually included in the generation context.
    Distinguishes excluded/quarantined IDs from completely hallucinated IDs when known IDs are supplied.
    """
    chunk_map = {rc.chunk_id: rc.chunk for rc in included_chunks}
    known_set = set(all_known_chunk_ids) if all_known_chunk_ids is not None else None
    cited_ids = extract_cited_chunk_ids(answer_text)

    citations: list[CitationEntry] = []
    for cid in cited_ids:
        chunk = chunk_map.get(cid)
        if chunk is not None:
            citations.append(
                CitationEntry(
                    chunk_id=cid,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    source=chunk.source,
                    excerpt=chunk.chunk_text[:200],
                    verified=True,
                )
            )
        else:
            reason = (
                "quarantined_or_not_in_context"
                if (known_set is not None and cid in known_set)
                else "hallucinated_nonexistent"
            )
            citations.append(
                CitationEntry(
                    chunk_id=cid,
                    doc_id="unknown",
                    filename="unverified",
                    page_number=None,
                    source=reason,
                    excerpt="",
                    verified=False,
                )
            )
    return citations
