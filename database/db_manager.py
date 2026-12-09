"""SQLite persistence manager using parameterized queries for RAGShield."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from database.models import (
    ChunkRecord,
    DocumentRecord,
    PipelineResponse,
    SecurityAssessment,
    utc_now_iso,
)

logger = logging.getLogger("ragshield.database")


class DatabaseManager:
    """Manages SQLite schema initialization, CRUD operations, and security/evaluation logs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create all required tables and indexes if they do not exist."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    doc_hash TEXT NOT NULL UNIQUE,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    upload_timestamp TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'indexed'
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    doc_hash TEXT NOT NULL,
                    upload_timestamp TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS index_metadata (
                    index_name TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    total_vectors INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_history (
                    query_id TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    pipeline_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    is_mock INTEGER NOT NULL,
                    total_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retrieval_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    dense_score REAL,
                    sparse_score REAL,
                    rrf_score REAL,
                    rerank_score REAL,
                    final_rank INTEGER NOT NULL,
                    retrieval_method TEXT NOT NULL,
                    included_in_context INTEGER NOT NULL,
                    FOREIGN KEY (query_id) REFERENCES query_history(query_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS security_assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT,
                    chunk_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_category TEXT NOT NULL,
                    detected_indicators TEXT NOT NULL,
                    detection_method TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    chunk_text_snapshot TEXT NOT NULL,
                    assessed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quarantine_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT,
                    chunk_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    quarantined_content TEXT NOT NULL,
                    quarantined_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS generated_responses (
                    query_id TEXT PRIMARY KEY,
                    pipeline_name TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    token_usage_json TEXT NOT NULL,
                    retrieval_ms REAL NOT NULL,
                    reranking_ms REAL NOT NULL,
                    security_ms REAL NOT NULL,
                    generation_ms REAL NOT NULL,
                    validation_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (query_id) REFERENCES query_history(query_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS validation_results (
                    query_id TEXT PRIMARY KEY,
                    passed INTEGER NOT NULL,
                    issues_json TEXT NOT NULL,
                    cited_chunk_ids_json TEXT NOT NULL,
                    valid_cited_chunk_ids_json TEXT NOT NULL,
                    unauthorized_output_detected INTEGER NOT NULL,
                    evidence_sufficient INTEGER NOT NULL,
                    faithfulness_score REAL NOT NULL,
                    used_fallback INTEGER NOT NULL,
                    regeneration_attempted INTEGER NOT NULL,
                    details TEXT NOT NULL,
                    validated_at TEXT NOT NULL,
                    FOREIGN KEY (query_id) REFERENCES query_history(query_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS experiment_configs (
                    experiment_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    is_mock INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    pipeline_name TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    per_query_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiment_configs(experiment_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS security_assessment_cache (
                    cache_key TEXT PRIMARY KEY,
                    chunk_content_hash TEXT NOT NULL,
                    detector_mode TEXT NOT NULL,
                    rule_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    detected_indicators TEXT NOT NULL,
                    detection_method TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_security_doc_id ON security_assessments(doc_id);
                CREATE INDEX IF NOT EXISTS idx_security_level ON security_assessments(risk_level);
                CREATE INDEX IF NOT EXISTS idx_quarantine_doc_id ON quarantine_events(doc_id);
                """
            )

    # ------------------------------------------------------------------
    # Document & Chunk operations
    # ------------------------------------------------------------------
    def get_document_by_hash(self, doc_hash: str) -> DocumentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_hash = ?",
                (doc_hash,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_id(self, doc_id: str) -> DocumentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY upload_timestamp DESC, filename ASC"
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def save_document_and_chunks(
        self, document: DocumentRecord, chunks: list[ChunkRecord]
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_type, file_size, doc_hash,
                    page_count, chunk_count, source, upload_timestamp, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.doc_id,
                    document.filename,
                    document.file_type,
                    document.file_size,
                    document.doc_hash,
                    document.page_count,
                    document.chunk_count,
                    document.source,
                    document.upload_timestamp,
                    document.status,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, filename, page_number, chunk_index,
                    chunk_text, source, doc_hash, upload_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.filename,
                        c.page_number,
                        c.chunk_index,
                        c.chunk_text,
                        c.source,
                        c.doc_hash,
                        c.upload_timestamp,
                    )
                    for c in chunks
                ],
            )

    def get_all_chunks(self) -> list[ChunkRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks ORDER BY doc_id ASC, chunk_index ASC"
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_by_doc_id(self, doc_id: str) -> list[ChunkRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                (doc_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and clean up associated chunks and security records."""
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT doc_id FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if not existing:
                return False
            conn.execute("DELETE FROM security_assessments WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM quarantine_events WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return True

    def clear_all_documents(self) -> None:
        """Remove all documents, chunks, and document-level security logs."""
        with self._connection() as conn:
            conn.execute("DELETE FROM security_assessments")
            conn.execute("DELETE FROM quarantine_events")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")

    def upsert_index_metadata(
        self,
        index_name: str,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        total_vectors: int,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO index_metadata (
                    index_name, embedding_model, chunk_size, chunk_overlap,
                    total_vectors, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(index_name) DO UPDATE SET
                    embedding_model = excluded.embedding_model,
                    chunk_size = excluded.chunk_size,
                    chunk_overlap = excluded.chunk_overlap,
                    total_vectors = excluded.total_vectors,
                    updated_at = excluded.updated_at
                """,
                (
                    index_name,
                    embedding_model,
                    chunk_size,
                    chunk_overlap,
                    total_vectors,
                    utc_now_iso(),
                ),
            )

    def get_index_metadata(self, index_name: str = "primary_faiss") -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM index_metadata WHERE index_name = ?",
                (index_name,),
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Pipeline execution, security & validation logging
    # ------------------------------------------------------------------
    def log_pipeline_execution(self, response: PipelineResponse) -> None:
        """Persist query history, retrieval scores, security assessments, and validation."""
        now = utc_now_iso()
        included_ids = {c.chunk_id for c in response.included_chunks}

        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_history (
                    query_id, query_text, pipeline_name, model_name, is_mock, total_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.query_id,
                    response.query,
                    response.pipeline_name,
                    response.model_name,
                    1 if response.is_mock else 0,
                    response.timings.total_ms,
                    now,
                ),
            )

            conn.executemany(
                """
                INSERT INTO retrieval_results (
                    query_id, chunk_id, dense_score, sparse_score, rrf_score,
                    rerank_score, final_rank, retrieval_method, included_in_context
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        response.query_id,
                        rc.chunk_id,
                        rc.dense_score,
                        rc.sparse_score,
                        rc.rrf_score,
                        rc.rerank_score,
                        rc.final_rank,
                        rc.retrieval_method,
                        1 if rc.chunk_id in included_ids else 0,
                    )
                    for rc in response.retrieved_chunks
                ],
            )

            for assessment in response.security_assessments:
                self._insert_security_assessment(conn, assessment, query_id=response.query_id)
                if assessment.recommended_action == "quarantine":
                    conn.execute(
                        """
                        INSERT INTO quarantine_events (
                            query_id, chunk_id, doc_id, filename, risk_score,
                            risk_category, reason, quarantined_content, quarantined_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            response.query_id,
                            assessment.chunk_id,
                            assessment.doc_id,
                            assessment.filename,
                            assessment.risk_score,
                            assessment.risk_category,
                            assessment.explanation,
                            assessment.chunk_text_snapshot,
                            assessment.assessed_at,
                        ),
                    )

            conn.execute(
                """
                INSERT OR REPLACE INTO generated_responses (
                    query_id, pipeline_name, answer_text, citations_json, token_usage_json,
                    retrieval_ms, reranking_ms, security_ms, generation_ms,
                    validation_ms, total_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.query_id,
                    response.pipeline_name,
                    response.answer,
                    json.dumps([c.to_dict() for c in response.citations]),
                    json.dumps(response.token_usage),
                    response.timings.retrieval_ms,
                    response.timings.reranking_ms,
                    response.timings.security_ms,
                    response.timings.generation_ms,
                    response.timings.validation_ms,
                    response.timings.total_ms,
                    now,
                ),
            )

            if response.validation_result is not None:
                vr = response.validation_result
                conn.execute(
                    """
                    INSERT OR REPLACE INTO validation_results (
                        query_id, passed, issues_json, cited_chunk_ids_json,
                        valid_cited_chunk_ids_json, unauthorized_output_detected,
                        evidence_sufficient, faithfulness_score, used_fallback,
                        regeneration_attempted, details, validated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        response.query_id,
                        1 if vr.passed else 0,
                        json.dumps(vr.issues),
                        json.dumps(vr.cited_chunk_ids),
                        json.dumps(vr.valid_cited_chunk_ids),
                        1 if vr.unauthorized_output_detected else 0,
                        1 if vr.evidence_sufficient else 0,
                        vr.faithfulness_score,
                        1 if vr.used_fallback else 0,
                        1 if vr.regeneration_attempted else 0,
                        vr.details,
                        now,
                    ),
                )

    def log_security_assessment(
        self, assessment: SecurityAssessment, query_id: str | None = None
    ) -> None:
        """Persist a single standalone security assessment (and quarantine event if high risk)."""
        with self._connection() as conn:
            self._insert_security_assessment(conn, assessment, query_id=query_id)
            if assessment.recommended_action == "quarantine":
                conn.execute(
                    """
                    INSERT INTO quarantine_events (
                        query_id, chunk_id, doc_id, filename, risk_score,
                        risk_category, reason, quarantined_content, quarantined_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        query_id,
                        assessment.chunk_id,
                        assessment.doc_id,
                        assessment.filename,
                        assessment.risk_score,
                        assessment.risk_category,
                        assessment.explanation,
                        assessment.chunk_text_snapshot,
                        assessment.assessed_at,
                    ),
                )

    @staticmethod
    def _insert_security_assessment(
        conn: sqlite3.Connection,
        assessment: SecurityAssessment,
        query_id: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO security_assessments (
                query_id, chunk_id, doc_id, filename, risk_score, risk_level,
                risk_category, detected_indicators, detection_method, explanation,
                recommended_action, chunk_text_snapshot, assessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_id,
                assessment.chunk_id,
                assessment.doc_id,
                assessment.filename,
                assessment.risk_score,
                assessment.risk_level,
                assessment.risk_category,
                json.dumps(assessment.detected_indicators),
                assessment.detection_method,
                assessment.explanation,
                assessment.recommended_action,
                assessment.chunk_text_snapshot,
                assessment.assessed_at,
            ),
        )

    def query_security_events(
        self,
        filename: str | None = None,
        risk_level: str | None = None,
        detection_method: str | None = None,
        date_prefix: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query recorded security assessments with optional parameterized filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if filename and filename != "All":
            clauses.append("filename = ?")
            params.append(filename)
        if risk_level and risk_level != "All":
            clauses.append("risk_level = ?")
            params.append(risk_level.lower())
        if detection_method and detection_method != "All":
            clauses.append("detection_method = ?")
            params.append(detection_method)
        if date_prefix:
            clauses.append("assessed_at LIKE ?")
            params.append(f"{date_prefix}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM security_assessments
            {where_sql}
            ORDER BY assessed_at DESC, id DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["detected_indicators"] = json.loads(item["detected_indicators"])
            results.append(item)
        return results

    def list_quarantine_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM quarantine_events ORDER BY quarantined_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_recent_queries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT q.*, g.answer_text, v.passed AS validation_passed
                FROM query_history q
                LEFT JOIN generated_responses g ON q.query_id = g.query_id
                LEFT JOIN validation_results v ON q.query_id = v.query_id
                ORDER BY q.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Experiments & Evaluation persistence
    # ------------------------------------------------------------------
    def save_experiment_results(
        self,
        experiment_id: str,
        experiment_name: str,
        dataset_version: str,
        model_name: str,
        is_mock: bool,
        config: dict[str, Any],
        pipeline_results: dict[str, dict[str, Any]],
    ) -> None:
        now = utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_configs (
                    experiment_id, experiment_name, dataset_version, model_name,
                    is_mock, config_json, executed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    experiment_name,
                    dataset_version,
                    model_name,
                    1 if is_mock else 0,
                    json.dumps(config),
                    now,
                ),
            )
            conn.execute(
                "DELETE FROM evaluation_results WHERE experiment_id = ?",
                (experiment_id,),
            )
            for pipeline_name, payload in pipeline_results.items():
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        experiment_id, pipeline_name, metrics_json, per_query_json, recorded_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        experiment_id,
                        pipeline_name,
                        json.dumps(payload.get("summary", {})),
                        json.dumps(payload.get("per_query", [])),
                        now,
                    ),
                )

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            configs = conn.execute(
                "SELECT * FROM experiment_configs ORDER BY executed_at DESC"
            ).fetchall()
            experiments: list[dict[str, Any]] = []
            for cfg in configs:
                exp = dict(cfg)
                exp["config"] = json.loads(exp.pop("config_json"))
                exp["is_mock"] = bool(exp["is_mock"])
                rows = conn.execute(
                    "SELECT * FROM evaluation_results WHERE experiment_id = ?",
                    (exp["experiment_id"],),
                ).fetchall()
                exp["pipelines"] = {
                    r["pipeline_name"]: {
                        "summary": json.loads(r["metrics_json"]),
                        "per_query": json.loads(r["per_query_json"]),
                        "recorded_at": r["recorded_at"],
                    }
                    for r in rows
                }
                experiments.append(exp)
        return experiments

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute live aggregate statistics directly from SQLite."""
        with self._connection() as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            total_assessed = conn.execute("SELECT COUNT(*) FROM security_assessments").fetchone()[0]
            flagged_chunks = conn.execute(
                "SELECT COUNT(*) FROM security_assessments WHERE risk_level IN ('medium', 'high')"
            ).fetchone()[0]
            quarantined_chunks = conn.execute(
                "SELECT COUNT(*) FROM quarantine_events"
            ).fetchone()[0]
            total_queries = conn.execute("SELECT COUNT(*) FROM query_history").fetchone()[0]
            risk_rows = conn.execute(
                "SELECT risk_level, COUNT(*) AS cnt FROM security_assessments GROUP BY risk_level"
            ).fetchall()
            cat_rows = conn.execute(
                "SELECT risk_category, COUNT(*) AS cnt FROM security_assessments GROUP BY risk_category"
            ).fetchall()

        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_assessed_chunks": total_assessed,
            "flagged_chunks": flagged_chunks,
            "quarantined_chunks": quarantined_chunks,
            "total_queries": total_queries,
            "risk_distribution": {r["risk_level"]: r["cnt"] for r in risk_rows},
            "category_distribution": {r["risk_category"]: r["cnt"] for r in cat_rows},
        }

    # ------------------------------------------------------------------
    # Security assessment cache operations
    # ------------------------------------------------------------------
    def get_cached_assessment(self, cache_key: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM security_assessment_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["detected_indicators"] = json.loads(item["detected_indicators"])
        return item

    def put_cached_assessment(
        self,
        cache_key: str,
        chunk_content_hash: str,
        detector_mode: str,
        rule_version: str,
        model_version: str,
        prompt_version: str,
        risk_score: float,
        risk_category: str,
        detected_indicators: list[str],
        detection_method: str,
        explanation: str,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO security_assessment_cache (
                    cache_key, chunk_content_hash, detector_mode, rule_version,
                    model_version, prompt_version, risk_score, risk_category,
                    detected_indicators, detection_method, explanation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    chunk_content_hash,
                    detector_mode,
                    rule_version,
                    model_version,
                    prompt_version,
                    risk_score,
                    risk_category,
                    json.dumps(detected_indicators),
                    detection_method,
                    explanation,
                    utc_now_iso(),
                ),
            )

    def clear_security_cache(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM security_assessment_cache")

    # ------------------------------------------------------------------
    # Row mapping helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_size=row["file_size"],
            doc_hash=row["doc_hash"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            source=row["source"],
            upload_timestamp=row["upload_timestamp"],
            status=row["status"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            filename=row["filename"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            chunk_text=row["chunk_text"],
            source=row["source"],
            doc_hash=row["doc_hash"],
            upload_timestamp=row["upload_timestamp"],
        )

