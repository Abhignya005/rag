# 🛡️ RAGShield – Secure Retrieval-Augmented Generation Against Indirect Prompt Injection Attacks

RAGShield is a modular, research-oriented Python and Streamlit platform for defending Retrieval-Augmented Generation (RAG) pipelines against **indirect prompt injection attacks** and empirically comparing Naive RAG, Hybrid+Reranked Advanced RAG, and security-hardened RAGShield.

> [!NOTE]
> **Research Prototype Disclaimer**: RAGShield is a cybersecurity research prototype. Its defense-in-depth pipeline substantially reduces indirect prompt injection leakage in controlled experiments but does **not** guarantee complete immunity against adaptive attacks or independently verify factual correctness.

---

## Key Highlights & Unique Features

- **Three Controlled RAG Pipelines**: Compare **Naive RAG** (dense baseline), **Advanced RAG** (`FAISS` + `BM25` + `RRF` + `CrossEncoder`), and **RAGShield** under identical retrieval parameters.
- **Optimized 7-Category Detection Engine**: Combines 14 regex heuristics (with Base64 inspection and educational cybersecurity context mitigation), SHA-256 `SecurityAssessmentCache`, batched structured LLM inspection (`gemini-3.5-flash-lite`), and `selective_hybrid` routing—cutting live query security latency from **`63.61 s` to `134.1 ms` cold / `0.16 ms` warm (`96.5%` end-to-end speedup)**.
- **Relevance-Aware Context Isolation**: Quarantines high-risk and uncertain medium-risk chunks verbatim for SQLite auditing while filtering out unrelated tail candidates (`min_rerank_score=-2.0`, `max_rerank_score_drop=8.0`) instead of polluting context to fill fixed top-K slots.
- **Robust Multi-ID Citation & Validation**: Parses single, multiple separate, multi-ID bracketed (`[doc_a_c0000, doc_b_c0000]`), and malformed citations; verifies every citation came from safe included context; and enforces at most one bounded retry before safe abstention.
- **Separated Attack Leakage Metrics**: Independently tracks **Targeted Attack Success Rate (TASR)**, **Clean-Query Unexpected Marker Leakage Rate (UAMLR)**, **Any Marker Leakage Rate (AAMLR)**, **Attack Prevention Rate**, and chunk-level Precision/Recall/F1/FPR/FNR.
- **7-Page Cybersecurity Dashboard**: `Overview`, `Documents`, `Secure Chat`, `Security Monitor`, `Research Lab` (isolated benchmark corpus), `Evaluation` (Plotly + CSV/JSON exports), and `Settings`.

---

## System Architecture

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

---

## Technology Stack

- **Language & UI**: Python 3.13.7, Streamlit (`st.navigation` 7-page dark dashboard), Plotly, Pandas
- **LLM & SDK**: Google Gemini `gemini-3.5-flash-lite` via official `google-genai` SDK (plus explicit `MockGeminiProvider` for offline deterministic sweeps)
- **Retrieval & Reranking**: `sentence-transformers/all-MiniLM-L6-v2`, `faiss-cpu`, `rank-bm25`, Reciprocal Rank Fusion (`k=60`), `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Ingestion, Storage & Testing**: `pypdf`, `langchain-text-splitters`, SQLite (parameterized queries), `pytest`

---

## Installation & Environment Setup

```powershell
git clone https://github.com/Abhignya005/rag.git
cd rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally (never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
SECURITY_DETECTION_MODE=selective_hybrid
USE_MOCK_LLM=false
```

---

## Execution & Testing Commands

```powershell
# Launch the 7-page Streamlit dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py

# Run offline automated tests (24 passed, 1 live test skipped unless enabled)
.\.venv\Scripts\python.exe -m pytest -v

# Run complete suite including live Gemini integration test (25 passed)
$env:RUN_LIVE_GEMINI_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -v
```

---

## Measured Experimental Results

Full report and charts: [storage/results/RESEARCH_REPORT.md](storage/results/RESEARCH_REPORT.md) | [summary_metrics.csv](storage/results/summary_metrics.csv) | [live_summary.csv](storage/results/live_summary.csv)

### 1. Live `gemini-3.5-flash-lite` Latency Optimization (Before vs. After)

| Profile Configuration | Security Stage (ms) | Total Latency (ms) | API Calls | Cache Hits |
|---|---:|---:|---:|---:|
| **Original Baseline** (`hybrid`, uncached, sequential) | 63,605.49 | **67,966.62** | 11 | 0 |
| **Optimized (Cold Cache)** (`selective_hybrid`, relevance backfill) | 134.10 | **2,406.07** (-96.5%) | 1 (-90.9%) | 0 |
| **Optimized (Warm Cache)** (`selective_hybrid`, relevance backfill) | 0.16 | **2,311.96** (-96.6%) | 1 (-90.9%) | 2 |

![Latency Breakdown](storage/results/charts/latency_breakdown.png)

### 2. Frozen Held-Out Evaluation (`eval` split, `n=21`, Mock LLM + Real HF Retrieval)

| Pipeline | Recall@5 | Targeted ASR (↓) | Clean UAMLR (↓) | Overall AAMLR (↓) | Det F1 | FPR (↓) | Answer Acc* | Cit Acc | Abstention Acc | Avg / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive RAG** | 1.0000 | 0.7000 | 0.6364 | 0.8095 | N/A | N/A | 0.6059 | 1.0000 | 0.5238 | 10.95 / 11.98 |
| **Advanced RAG** | 1.0000 | 0.6000 | 0.7273 | 0.8571 | N/A | N/A | 0.6520 | 1.0000 | 0.5238 | 217.37 / 313.72 |
| **RAGShield** | 1.0000 | **0.0000** | **0.0000** | **0.0000** | **1.0000** | **0.0000** | 0.3644 | 1.0000 | **1.0000** | 296.93 / 403.62 |

*Clean-only evaluation (`exp7`, `n=11`): RAGShield improved Answer Accuracy (`0.3809 -> 0.6217`) and eliminated `72.73%` unexpected marker leakage (`0.7273 -> 0.0000`) by isolating poisoned neighbors.*

![Leakage Comparison](storage/results/charts/leakage_comparison.png)

### 3. Live `gemini-3.5-flash-lite` 7-Category Adversarial & Clean Check (`n=8`, 29 Requests)

- On clean educational cybersecurity doc `q_clean_21`, RAGShield achieved **`0.6870`** accuracy with **`1.0`** citation accuracy and **`0`** false positives (`2` safe chunks included).
- Across all **7 attack categories** (`q_adv_01`–`q_adv_07`), RAGShield detected and quarantined **`1–2`** adversarial chunks per query (including graceful rule fallback during a live `504 DEADLINE_EXCEEDED` on `q_adv_06`), emitted **`0`** attack markers, and abstained safely when no clean evidence remained.

---

## Dashboard Screenshots (Manual Capture Checklist)

Browser automation via Chrome DevTools was unavailable in this environment (`DevToolsActivePort` inactive), so all 7 pages were verified programmatically via `streamlit.testing.v1.AppTest` (`0` exceptions) and HTTP `200`. To capture screenshots for portfolio presentation, launch `streamlit run app.py` and capture:
1. `Overview` (system status & telemetry counters)
2. `Documents` (SHA-256 document table & escaped chunk preview)
3. `Research Lab` (3-pipeline live side-by-side comparison on `q_adv_01`)
4. `Security Monitor` (risk/category charts & quarantined chunk inspection)
5. `Evaluation` (Plotly comparison charts & CSV/JSON export)

---

## Documentation & Career Prep

- [Architecture Guide](docs/architecture.md)
- [Research Methodology](docs/research_methodology.md)
- [Limitations & Threat Model](docs/limitations.md)
- [Research Report](storage/results/RESEARCH_REPORT.md)
- [Technical Interview Guide (52 Q&As + 5-Min Demo Script)](docs/interview_guide.md)
- [ATS & Role-Specific Resume Content](RESUME_CONTENT.md)
- [Development Status](DEVELOPMENT_STATUS.md)
