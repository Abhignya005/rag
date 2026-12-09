"""Configurable recursive text chunking with full metadata preservation."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import AppSettings
from core.document_loader import LoadedDocument
from database.models import ChunkRecord, utc_now_iso


class TextChunker:
    """Splits validated documents into overlapping chunks with provenance metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "TextChunker":
        return cls(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    def split_document(
        self,
        document: LoadedDocument,
        upload_timestamp: str | None = None,
    ) -> list[ChunkRecord]:
        """Split each extracted page into ChunkRecords preserving all required metadata."""
        timestamp = upload_timestamp or utc_now_iso()
        chunks: list[ChunkRecord] = []
        chunk_counter = 0

        for page in document.pages:
            raw_chunks = self._splitter.split_text(page.text)
            for piece in raw_chunks:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunk_id = f"{document.doc_id}_c{chunk_counter:04d}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=chunk_counter,
                        chunk_text=cleaned,
                        source=document.source,
                        doc_hash=document.doc_hash,
                        upload_timestamp=timestamp,
                    )
                )
                chunk_counter += 1

        return chunks

