# RAGShield System Architecture

## 1. Architectural Overview

RAGShield is a modular Python research system designed to study and mitigate **indirect prompt injection attacks** in Retrieval-Augmented Generation (RAG). Untrusted external documents are ingested, indexed, retrieved, assessed for embedded directives, isolated prior to generation, and verified post-generation.

```mermaid
flowchart TD
    A["Document Upload (PDF / TXT / MD)"] --> B["File Validation & SHA-256 Deduplication"]
    B --> C["Text Extraction & Normalization"]
    C --> D["Recursive Chunking (800 / 150) + Metadata"]
    D --> E["SentenceTransformer Embeddings (all-MiniLM-L6-v2)"]
    E --> F["FAISS Vector Index + Safe JSON Metadata"]
    D --> G["BM25 Keyword Index"]

    Q["User Query"] --> H["Dense FAISS Retrieval (Top 15)"]
    Q --> I["Sparse BM25 Retrieval (Top 15)"]
    H --> J["Reciprocal Rank Fusion (k=60)"]
    I --> J
    J --> K["Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)"]

    K --> L["Prompt Injection Detector (Rule + Optional LLM)"]
    L --> M{"Risk Classification"}
    M -- "Low Risk" --> N["Context Isolation: Allow"]
    M -- "Medium Risk" --> O["Verify or Exclude + Bounded Backfill"]
    M -- "High Risk" --> P["Quarantine & Audit Log (SQLite)"]

    N --> R["Secure Prompt Construction (Instruction / Data Separation)"]
    O --> R
    R --> S["Google Gemini Generation (No Privileged Tools)"]
    S --> T["Response & Citation Validator"]
    T -- "Pass" --> U["Final Cited Answer"]
    T -- "Fail (1 Bounded Retry)" --> R
    T -- "Fail Again" --> V["Safe Abstention / Fallback Response"]
```

## 2. Module Responsibilities

| Package | Responsibility | Key Files |
|---|---|---|
| `config/` | Validated runtime configuration, logging, security taxonomy & heuristic rules | `settings.py`, `security_config.py` |
| `core/` | Untrusted file validation, PDF/TXT/MD extraction, chunking, embeddings, FAISS index, ingestion orchestration | `document_loader.py`, `text_splitter.py`, `embeddings.py`, `vector_store.py`, `metadata_manager.py`, `ingestion_service.py` |
| `retrieval/` | Dense FAISS search, BM25 sparse search, Reciprocal Rank Fusion, Cross-Encoder reranking | `dense_retriever.py`, `sparse_retriever.py`, `rank_fusion.py`, `reranker.py`, `hybrid_retriever.py` |
| `security/` | Heuristic rule engine, optional LLM security inspector, risk classification, context isolation, secure prompt builder, response validator | `rule_engine.py`, `llm_detector.py`, `injection_detector.py`, `risk_assessment.py`, `context_isolation.py`, `secure_prompt.py`, `response_validator.py` |
| `generation/` | Official Google GenAI SDK wrapper with retries/timeouts, explicit mock test provider, citation extraction | `gemini_client.py`, `citation_manager.py`, `answer_generator.py` |
| `pipelines/` | Three independently selectable pipelines and shared runtime wiring | `naive_rag.py`, `advanced_rag.py`, `secure_rag.py`, `runtime.py` |
| `evaluation/` | Retrieval, security, and response metrics, controlled benchmark suite, CSV/JSON report export | `retrieval_metrics.py`, `security_metrics.py`, `response_metrics.py`, `benchmark.py`, `report_generator.py` |
| `database/` | Parameterized SQLite persistence for documents, chunks, queries, security assessments, quarantine logs, and experiments | `models.py`, `db_manager.py` |
| `pages/` & `app.py` | Seven-page dark cybersecurity Streamlit research dashboard | `app.py`, `ui_helpers.py`, `pages/1_Documents.py` .. `pages/6_Settings.py` |

## 3. Data Flow & Security Boundaries

1. **Untrusted Input Boundary**: Every uploaded file is treated as untrusted data. Filenames are sanitized against path traversal, file types and sizes are validated, and content is never executed or rendered as raw HTML.
2. **Safe Persistence**: Vector-to-chunk metadata is stored in JSON (`metadata.json`) rather than Python `pickle` files to avoid unsafe deserialization risks. SQLite operations use parameterized SQL queries exclusively.
3. **Controlled Pipeline Parity**: Pipelines B (`Advanced RAG`) and C (`RAGShield`) share the exact same `HybridRetriever` configuration (`dense_top_k=15`, `sparse_top_k=15`, `rrf_k=60`, `rerank_top_k=10`, `final_context_k=5`) so security differences can be measured under controlled conditions.
4. **Privilege Minimization**: The generation model is invoked with zero tool declarations (no shell, filesystem, email, or browsing capabilities).
5. **Auditability**: Original chunk text is preserved verbatim in `chunks`, `security_assessments`, and `quarantine_events` without silent factual rewriting.

