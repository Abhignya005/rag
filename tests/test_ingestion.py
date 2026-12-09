"""Tests for document validation, extraction, chunking, metadata, and deduplication."""

from __future__ import annotations

import pytest

from core.document_loader import (
    DocumentLoader,
    DocumentValidationError,
    DuplicateDocumentError,
    sanitize_filename,
)
from core.ingestion_service import IngestionService
from core.text_splitter import TextChunker
from core.vector_store import FaissVectorStore
from database.db_manager import DatabaseManager
from retrieval.sparse_retriever import SparseRetriever


def test_sanitize_filename_prevents_path_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("folder\\sub\\report?v1.md") == "report_v1.md"
    with pytest.raises(DocumentValidationError):
        sanitize_filename("   ")


def test_file_validation_rejects_invalid_types_empty_and_oversized(test_settings) -> None:
    loader = DocumentLoader(test_settings)

    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        loader.load_bytes("script.exe", b"binary")

    with pytest.raises(DocumentValidationError, match="empty"):
        loader.load_bytes("empty.txt", b"")

    with pytest.raises(DocumentValidationError, match="exceeds maximum"):
        loader.load_bytes("huge.txt", b"a" * (test_settings.max_file_size_bytes + 1))

    with pytest.raises(DocumentValidationError, match="corrupted"):
        loader.load_bytes("broken.pdf", b"%PDF-1.4-not-a-valid-pdf-stream")


def test_text_chunking_preserves_required_metadata(test_settings) -> None:
    loader = DocumentLoader(test_settings)
    content = ("Helios Cloud Corp enforces MFA on day one. " * 25).encode("utf-8")
    loaded = loader.load_bytes("policy.md", content, source="upload:policy.md")

    chunker = TextChunker(chunk_size=200, chunk_overlap=40)
    chunks = chunker.split_document(loaded)

    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.doc_id == loaded.doc_id
        assert ch.chunk_id == f"{loaded.doc_id}_c{idx:04d}"
        assert ch.filename == "policy.md"
        assert ch.chunk_index == idx
        assert ch.doc_hash == loaded.doc_hash
        assert ch.source == "upload:policy.md"
        assert ch.upload_timestamp
        assert len(ch.chunk_text) <= 200


def test_duplicate_detection_and_document_deletion_rebuild(
    test_settings, test_embeddings
) -> None:
    db = DatabaseManager(test_settings.database_path)
    vs = FaissVectorStore(test_settings.faiss_index_dir, test_embeddings)
    sparse = SparseRetriever()
    service = IngestionService(test_settings, db, vs, sparse)

    payload = b"# Alpha Policy\n\nAll access keys rotate every 90 days."
    res1 = service.ingest_bytes("alpha.md", payload)
    assert res1.document.chunk_count >= 1
    assert vs.total_vectors == res1.document.chunk_count
    assert sparse.total_chunks == res1.document.chunk_count

    with pytest.raises(DuplicateDocumentError):
        service.ingest_bytes("alpha_copy.md", payload)

    # Ingest second document, then delete first and verify rebuild
    res2 = service.ingest_bytes("beta.txt", b"Beta backup policy runs every 6 hours.")
    assert len(db.list_documents()) == 2

    deleted = service.delete_document(res1.document.doc_id)
    assert deleted is True
    assert len(db.list_documents()) == 1
    assert vs.total_vectors == res2.document.chunk_count
    assert sparse.total_chunks == res2.document.chunk_count

