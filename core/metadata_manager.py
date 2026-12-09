"""Safe JSON-based metadata manager mapping FAISS index positions to chunk metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from database.models import ChunkRecord


class MetadataManager:
    """Persists vector-to-chunk mappings using safe JSON serialization (no pickle)."""

    def __init__(self, metadata_path: Path | str) -> None:
        self.metadata_path = Path(metadata_path)
        self.chunk_ids: list[str] = []
        self.chunks_by_id: dict[str, ChunkRecord] = {}
        self.extra: dict[str, Any] = {}

    def clear(self) -> None:
        self.chunk_ids = []
        self.chunks_by_id = {}
        self.extra = {}

    def add_chunks(self, chunks: list[ChunkRecord]) -> None:
        for chunk in chunks:
            if chunk.chunk_id in self.chunks_by_id:
                continue
            self.chunk_ids.append(chunk.chunk_id)
            self.chunks_by_id[chunk.chunk_id] = chunk

    def get_by_position(self, position: int) -> ChunkRecord | None:
        if position < 0 or position >= len(self.chunk_ids):
            return None
        chunk_id = self.chunk_ids[position]
        return self.chunks_by_id.get(chunk_id)

    def get_by_id(self, chunk_id: str) -> ChunkRecord | None:
        return self.chunks_by_id.get(chunk_id)

    def save(self, extra: dict[str, Any] | None = None) -> None:
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if extra is not None:
            self.extra = extra
        payload = {
            "version": 1,
            "extra": self.extra,
            "chunk_ids": self.chunk_ids,
            "chunks": [self.chunks_by_id[cid].to_dict() for cid in self.chunk_ids],
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> bool:
        """Load safe JSON metadata if present and valid. Returns True if loaded."""
        if not self.metadata_path.exists():
            return False
        raw = self.metadata_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Unsupported or corrupted vector metadata format.")
        self.extra = dict(data.get("extra", {}))
        self.chunk_ids = []
        self.chunks_by_id = {}
        for item in data.get("chunks", []):
            chunk = ChunkRecord(
                chunk_id=str(item["chunk_id"]),
                doc_id=str(item["doc_id"]),
                filename=str(item["filename"]),
                page_number=item.get("page_number"),
                chunk_index=int(item["chunk_index"]),
                chunk_text=str(item["chunk_text"]),
                source=str(item["source"]),
                doc_hash=str(item["doc_hash"]),
                upload_timestamp=str(item["upload_timestamp"]),
            )
            self.chunk_ids.append(chunk.chunk_id)
            self.chunks_by_id[chunk.chunk_id] = chunk
        return True

