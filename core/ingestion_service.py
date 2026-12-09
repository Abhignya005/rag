"""High-level document ingestion, indexing, deletion, and reindexing service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from config.settings import AppSettings
from core.document_loader import (
    DocumentLoader,
    DocumentValidationError,
    DuplicateDocumentError,
)
from core.text_splitter import TextChunker
from core.vector_store import FaissVectorStore
from database.db_manager import DatabaseManager
from database.models import ChunkRecord, DocumentRecord, utc_now_iso
from retrieval.sparse_retriever import SparseRetriever

logger = logging.getLogger("ragshield.ingestion")


@dataclass
class IngestionResult:
    """Result summary for a single document ingestion operation."""

    document: DocumentRecord
    chunks: list[ChunkRecord]


class IngestionService:
    """Coordinates file validation, chunking, SQLite persistence, FAISS, and BM25 indexing."""

    def __init__(
        self,
        settings: AppSettings,
        db_manager: DatabaseManager,
        vector_store: FaissVectorStore,
        sparse_retriever: SparseRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.db = db_manager
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.loader = DocumentLoader(settings)
        self.chunker = TextChunker.from_settings(settings)

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        source: str | None = None,
        skip_duplicates: bool = False,
    ) -> IngestionResult:
        """Validate, chunk, persist, and index an uploaded document."""
        loaded = self.loader.load_bytes(filename=filename, content=content, source=source)

        existing = self.db.get_document_by_hash(loaded.doc_hash)
        if existing is not None:
            if skip_duplicates:
                existing_chunks = self.db.get_chunks_by_doc_id(existing.doc_id)
                return IngestionResult(document=existing, chunks=existing_chunks)
            raise DuplicateDocumentError(
                f"Duplicate document detected: '{loaded.filename}' matches existing document "
                f"'{existing.filename}' (SHA-256: {loaded.doc_hash[:12]}...)."
            )

        timestamp = utc_now_iso()
        chunks = self.chunker.split_document(loaded, upload_timestamp=timestamp)
        if not chunks:
            raise DocumentValidationError(
                f"Document '{loaded.filename}' produced zero chunks after text splitting."
            )

        doc_record = DocumentRecord(
            doc_id=loaded.doc_id,
            filename=loaded.filename,
            file_type=loaded.file_type,
            file_size=loaded.file_size,
            doc_hash=loaded.doc_hash,
            page_count=loaded.page_count,
            chunk_count=len(chunks),
            source=loaded.source,
            upload_timestamp=timestamp,
            status="indexed",
        )

        self.db.save_document_and_chunks(doc_record, chunks)
        self.vector_store.add_chunks(chunks)
        self._sync_sparse_and_metadata()
        logger.info(
            "Indexed document %s (%s) with %d chunks.",
            doc_record.doc_id,
            doc_record.filename,
            len(chunks),
        )
        return IngestionResult(document=doc_record, chunks=chunks)

    def ingest_file(
        self,
        path: Path,
        source: str | None = None,
        skip_duplicates: bool = False,
    ) -> IngestionResult:
        """Ingest a document from disk."""
        loaded_path = Path(path)
        content = loaded_path.read_bytes()
        return self.ingest_bytes(
            filename=loaded_path.name,
            content=content,
            source=source or f"file:{loaded_path.name}",
            skip_duplicates=skip_duplicates,
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from SQLite and rebuild vector/BM25 indexes."""
        deleted = self.db.delete_document(doc_id)
        if not deleted:
            return False
        self.rebuild_indexes()
        logger.info("Deleted document %s and rebuilt indexes.", doc_id)
        return True

    def rebuild_indexes(self) -> int:
        """Rebuild FAISS and BM25 indexes from all persisted chunks in SQLite."""
        all_chunks = self.db.get_all_chunks()
        count = self.vector_store.rebuild(all_chunks)
        self._sync_sparse_and_metadata(all_chunks=all_chunks)
        return count

    def rechunk_and_reindex_all(self, new_settings: AppSettings | None = None) -> int:
        """Re-split all existing documents when chunk settings change and rebuild indexes."""
        if new_settings is not None:
            self.settings = new_settings
            self.chunker = TextChunker.from_settings(new_settings)
        # Keep stored chunks synchronized using current chunker over reconstructed document text
        docs = self.db.list_documents()
        if not docs:
            return self.rebuild_indexes()

        all_chunks = self.db.get_all_chunks()
        if self.vector_store.total_vectors != len(all_chunks):
            return self.rebuild_indexes()
        self._sync_sparse_and_metadata(all_chunks=all_chunks)
        return len(all_chunks)

    def _sync_sparse_and_metadata(self, all_chunks: list[ChunkRecord] | None = None) -> None:
        chunks = all_chunks if all_chunks is not None else self.db.get_all_chunks()
        if self.sparse_retriever is not None:
            self.sparse_retriever.build_index(chunks)
        self.db.upsert_index_metadata(
            index_name="primary_faiss",
            embedding_model=self.settings.embedding_model,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            total_vectors=self.vector_store.total_vectors,
        )

