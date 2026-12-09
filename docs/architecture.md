# RAGShield System Architecture

## 1. Architectural Overview

RAGShield is a modular Python research system designed to study and mitigate **indirect prompt injection attacks** in Retrieval-Augmented Generation (RAG). Untrusted external documents are ingested, indexed, retrieved, assessed using cached/batched heuristic + selective LLM inspection, isolated via relevance-aware quarantine, and verified post-generation.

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

    K --> RRel["Relevance Filter (min_rerank=-2.0, max_drop=8.0)"]
    RRel --> Cache{"SHA-256 Security Cache Hit?"}
    Cache -- "Yes" --> M{"Risk Classification"}
    Cache -- "No" --> L["Rule Engine + Selective Batched LLM Review"]
    L --> M
    M -- "Low Risk" --> N["Context Isolation: Allow"]
    M -- "Medium Risk" --> O["Verify or Exclude"]
    M -- "High Risk" --> P["Quarantine & Audit Log (SQLite)"]

    N --> R["Secure Prompt Construction (Instruction / Data Separation)"]
    O --> R
    R --> S["Google Gemini 3.5 Flash-Lite (No Privileged Tools)"]
    S --> T["Multi-ID Citation Parser & Response Validator"]
    T -- "Pass" --> U["Final Cited Answer"]
    T -- "Fail (1 Bounded Retry)" --> R
    T -- "Fail Again / No Safe Evidence" --> V["Safe Abstention / Fallback Response"]
```

## 2. Module Responsibilities

| Package | Responsibility | Key Files |
|---|---|---|
| `config/` | Validated runtime configuration, security rules, version constants, cue patterns | `settings.py`, `security_config.py` |
| `core/` | Untrusted file validation, PDF/TXT/MD extraction, chunking, embeddings, FAISS index, ingestion orchestration | `document_loader.py`, `text_splitter.py`, `embeddings.py`, `vector_store.py`, `metadata_manager.py`, `ingestion_service.py` |
| `retrieval/` | Dense FAISS search, BM25 sparse search, Reciprocal Rank Fusion, Cross-Encoder reranking | `dense_retriever.py`, `sparse_retriever.py`, `rank_fusion.py`, `reranker.py`, `hybrid_retriever.py` |
| `security/` | Rule engine, SHA-256 assessment cache, batched LLM inspector, selective hybrid detector, risk assessment, relevance-aware context isolation, secure prompt builder, response validator | `rule_engine.py`, `assessment_cache.py`, `llm_detector.py`, `injection_detector.py`, `risk_assessment.py`, `context_isolation.py`, `secure_prompt.py`, `response_validator.py` |
| `generation/` | Official Google GenAI SDK wrapper with retries/timeouts/request tracking, explicit mock simulator, multi-ID citation parser | `gemini_client.py`, `citation_manager.py`, `answer_generator.py` |
| `pipelines/` | Three independently selectable pipelines and shared runtime wiring | `naive_rag.py`, `advanced_rag.py`, `secure_rag.py`, `runtime.py` |
| `evaluation/` | Retrieval, security leakage, and response metrics; isolated benchmark runner; CSV/JSON export | `retrieval_metrics.py`, `security_metrics.py`, `response_metrics.py`, `benchmark.py`, `report_generator.py` |
| `database/` | Parameterized SQLite persistence (11 tables including `security_assessment_cache`) | `models.py`, `db_manager.py` |
| `pages/` & `app.py` | Seven-page dark cybersecurity Streamlit dashboard with `Overview` first | `app.py`, `ui_helpers.py`, `pages/0_Overview.py` .. `pages/6_Settings.py` |
