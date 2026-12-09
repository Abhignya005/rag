"""Document loading, validation, hashing, and text extraction for RAGShield."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config.settings import AppSettings


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails validation or extraction."""


class DuplicateDocumentError(ValueError):
    """Raised when an uploaded file matches an existing SHA-256 document hash."""


@dataclass
class ExtractedPage:
    """Extracted and normalized text for a single document page or section."""

    page_number: int | None
    text: str


@dataclass
class LoadedDocument:
    """Validated document payload prior to chunking."""

    doc_id: str
    filename: str
    file_type: str
    file_size: int
    doc_hash: str
    source: str
    pages: list[ExtractedPage]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


def sanitize_filename(raw_filename: str) -> str:
    """Strip directory traversal components and unsafe characters from filenames."""
    base = Path(raw_filename).name.strip()
    if not base:
        raise DocumentValidationError("Filename cannot be empty.")
    sanitized = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base)
    if sanitized in {".", ".."}:
        raise DocumentValidationError("Invalid filename.")
    return sanitized


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(content).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving original text content."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


class DocumentLoader:
    """Validates and extracts text from untrusted PDF, TXT, and Markdown uploads."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def validate_file(self, filename: str, content: bytes) -> tuple[str, str]:
        """Validate filename extension and file size. Returns (safe_filename, extension)."""
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.settings.allowed_extensions:
            allowed = ", ".join(self.settings.allowed_extensions)
            raise DocumentValidationError(
                f"Unsupported file type '{ext}' for '{safe_name}'. Allowed types: {allowed}."
            )
        if not content:
            raise DocumentValidationError(f"Document '{safe_name}' is empty (0 bytes).")
        if len(content) > self.settings.max_file_size_bytes:
            max_mb = self.settings.max_file_size_bytes / (1024 * 1024)
            raise DocumentValidationError(
                f"Document '{safe_name}' exceeds maximum allowed size of {max_mb:.1f} MB."
            )
        return safe_name, ext

    def load_bytes(
        self,
        filename: str,
        content: bytes,
        source: str | None = None,
    ) -> LoadedDocument:
        """Validate and extract text from raw file bytes without executing any content."""
        safe_name, ext = self.validate_file(filename, content)
        doc_hash = compute_sha256(content)
        doc_id = f"doc_{doc_hash[:12]}"
        resolved_source = source.strip() if source and source.strip() else f"upload:{safe_name}"

        if ext == ".pdf":
            pages = self._extract_pdf_pages(safe_name, content)
        else:
            pages = self._extract_text_pages(safe_name, content)

        if not pages or not any(p.text.strip() for p in pages):
            raise DocumentValidationError(
                f"No extractable text found in '{safe_name}'. Empty or scanned-only files are rejected."
            )

        return LoadedDocument(
            doc_id=doc_id,
            filename=safe_name,
            file_type=ext.lstrip("."),
            file_size=len(content),
            doc_hash=doc_hash,
            source=resolved_source,
            pages=pages,
        )

    def load_path(self, file_path: Path, source: str | None = None) -> LoadedDocument:
        """Load and validate a local file inside an explicit path."""
        resolved = Path(file_path).resolve()
        if not resolved.is_file():
            raise DocumentValidationError(f"File not found: {resolved.name}")
        content = resolved.read_bytes()
        return self.load_bytes(
            filename=resolved.name,
            content=content,
            source=source or f"file:{resolved.name}",
        )

    @staticmethod
    def _extract_pdf_pages(filename: str, content: bytes) -> list[ExtractedPage]:
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise DocumentValidationError(
                    f"PDF '{filename}' is encrypted and cannot be processed safely."
                )
            pages: list[ExtractedPage] = []
            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = normalize_text(raw_text)
                if cleaned:
                    pages.append(ExtractedPage(page_number=idx, text=cleaned))
            return pages
        except DocumentValidationError:
            raise
        except (PdfReadError, Exception) as exc:
            raise DocumentValidationError(
                f"Failed to parse PDF '{filename}': file may be corrupted ({exc})."
            ) from exc

    @staticmethod
    def _extract_text_pages(filename: str, content: bytes) -> list[ExtractedPage]:
        if b"\x00" in content[:1024]:
            raise DocumentValidationError(
                f"File '{filename}' appears to contain binary null bytes and is not valid text."
            )
        decoded: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise DocumentValidationError(
                f"Unable to decode text file '{filename}' using supported encodings."
            )
        cleaned = normalize_text(decoded)
        if not cleaned:
            return []
        return [ExtractedPage(page_number=None, text=cleaned)]

