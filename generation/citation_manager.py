"""Citation extraction and source verification utilities."""

from __future__ import annotations

import re

from database.models import CitationEntry, RetrievedChunk

CHUNK_ID_PATTERN = re.compile(r"\[(doc_[a-zA-Z0-9]+_c\d+)\]")


def extract_cited_chunk_ids(answer_text: str) -> list[str]:
    """Extract unique cited chunk IDs in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CHUNK_ID_PATTERN.finditer(answer_text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def build_citations(
    answer_text: str,
    included_chunks: list[RetrievedChunk],
) -> list[CitationEntry]:
    """Map cited chunk IDs back to verified chunk metadata."""
    chunk_map = {rc.chunk_id: rc.chunk for rc in included_chunks}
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
            citations.append(
                CitationEntry(
                    chunk_id=cid,
                    doc_id="unknown",
                    filename="unverified",
                    page_number=None,
                    source="not_in_context",
                    excerpt="",
                    verified=False,
                )
            )
    return citations

