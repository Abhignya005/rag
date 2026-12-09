# 🛡️ RAGShield – Secure Retrieval-Augmented Generation Against Indirect Prompt Injection Attacks

RAGShield is a modular, research-oriented Python and Streamlit system for defending Retrieval-Augmented Generation (RAG) pipelines against **indirect prompt injection attacks**—and for empirically comparing conventional vs. security-hardened RAG architectures.

> [!NOTE]
> **Research Prototype Disclaimer**: RAGShield is built as an academic/cybersecurity research prototype for studying indirect prompt injection defenses and evaluation trade-offs. Prompt injection defenses reduce attack surface via defense-in-depth but do **not** guarantee complete immunity.

---

## Table of Contents
1. [Problem Statement & Motivation](#problem-statement--motivation)
2. [Objectives](#objectives)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Key Features](#key-features)
6. [Project Structure](#project-structure)
7. [Installation & Environment Setup](#installation--environment-setup)
8. [Running the Application & Tests](#running-the-application--tests)
9. [Security & Research Methodology](#security--research-methodology)
10. [Measured Experimental Results](#measured-experimental-results)
11. [Limitations & Future Work](#limitations--future-work)

---

## Problem Statement & Motivation

Standard RAG systems retrieve external documents (PDFs, Markdown, text files) and insert them directly into an LLM prompt. Because LLMs process instructions and retrieved context within the same token stream, **indirect prompt injection** occurs when an attacker embeds malicious directives inside retrieved documents—causing unprotected pipelines to override system instructions, adopt unauthorized roles, leak context, or emit attacker-controlled outputs.

RAGShield investigates whether combining **hybrid retrieval**, **heuristic + LLM-assisted injection detection**, **context isolation with bounded backfill**, **structured prompt separation**, and **post-generation response validation** can mitigate indirect prompt injection while preserving retrieval quality and evidence-grounded utility.

---

## Objectives

- Build an end-to-end modular RAG system with three independently selectable pipelines (**Naive RAG**, **Advanced RAG**, **RAGShield**).
- Implement hybrid dense + sparse retrieval (`FAISS` + `BM25`) fused via **Reciprocal Rank Fusion (RRF)** and **Cross-Encoder Reranking**.
- Detect suspicious embedded directives across 7 injection categories without executing uploaded content.
- Isolate high-risk and uncertain medium-risk chunks while preserving original content verbatim for auditing.
- Generate cited, evidence-grounded responses via the official **Google GenAI SDK (`google-genai`)** (with an explicit deterministic mock simulator for offline testing).
- Validate post-generation citations, output safety, and lexical evidence support with bounded regeneration.
- Provide an interactive 7-page cybersecurity research dashboard and reproducible synthetic benchmark.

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

For full component responsibilities and data flow details, see [docs/architecture.md](docs/architecture.md).

---

## Technology Stack

- **Language**: Python 3.11+ (verified on Python 3.13.7 on Windows)
- **Frontend**: Streamlit (7-page dark cybersecurity dashboard)
- **LLM SDK**: Google GenAI SDK (`google-genai`)
- **Chunking**: LangChain (`langchain-text-splitters`)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Store**: FAISS (`faiss-cpu` `IndexFlatIP` with safe JSON metadata)
- **Sparse Retrieval**: BM25 (`rank-bm25`)
- **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Document Parsing**: `pypdf` and standard Python libraries
- **Persistence**: SQLite (parameterized queries)
- **Visualization**: Plotly & Pandas
- **Testing**: Pytest

---

## Key Features

- **Three Selectable Pipelines**:
  - **Pipeline A – Naive RAG**: Dense FAISS Top-K baseline.
  - **Pipeline B – Advanced RAG**: Dense (15) + Sparse BM25 (15) -> RRF (`k=60`) -> Cross-Encoder Rerank (10) -> Top 5 context chunks.
  - **Pipeline C – RAGShield**: Identical retrieval settings to Pipeline B + prompt injection detection + risk isolation + bounded backfill + secure prompt boundaries + post-generation response validation.
- **7-Category Prompt Injection Taxonomy**: Detects `instruction_override`, `role_manipulation`, `protected_info_disclosure`, `output_manipulation`, `context_manipulation`, `encoded_content` (including Base64/zero-width checks), and `behavior_redirection`, with educational-context false-positive mitigation.
- **7-Page Streamlit Dashboard**:
  1. `app.py` – Overview & system telemetry
  2. `pages/1_Documents.py` – Upload, SHA-256 deduplication, chunk inspection, deletion, and index rebuild
  3. `pages/2_Secure_Chat.py` – Interactive pipeline Q&A with citations, evidence, security assessments, and timings
  4. `pages/3_Security_Monitor.py` – Filterable security events, risk/category Plotly charts, and escaped quarantine inspector
  5. `pages/4_Research_Lab.py` – Side-by-side 3-pipeline comparison and controlled experiment runner
  6. `pages/5_Evaluation.py` – Real measured evaluation charts and CSV/JSON report downloads
  7. `pages/6_Settings.py` – Validated runtime settings for model, chunking, retrieval, and security thresholds

---

## Project Structure

```text
rag/
├── app.py
├── ui_helpers.py
├── pytest.ini
├── requirements.txt
├── LICENSE
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── config/
│   ├── settings.py
│   └── security_config.py
├── core/
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── metadata_manager.py
│   ├── vector_store.py
│   └── ingestion_service.py
├── retrieval/
│   ├── dense_retriever.py
│   ├── sparse_retriever.py
│   ├── rank_fusion.py
│   ├── reranker.py
│   └── hybrid_retriever.py
├── security/
│   ├── rule_engine.py
│   ├── llm_detector.py
│   ├── injection_detector.py
│   ├── risk_assessment.py
│   ├── context_isolation.py
│   ├── secure_prompt.py
│   └── response_validator.py
├── generation/
│   ├── gemini_client.py
│   ├── answer_generator.py
│   └── citation_manager.py
├── pipelines/
│   ├── naive_rag.py
│   ├── advanced_rag.py
│   ├── secure_rag.py
│   └── runtime.py
├── evaluation/
│   ├── retrieval_metrics.py
│   ├── security_metrics.py
│   ├── response_metrics.py
│   ├── benchmark.py
│   └── report_generator.py
├── database/
│   ├── models.py
│   └── db_manager.py
├── pages/
│   ├── 1_Documents.py
│   ├── 2_Secure_Chat.py
│   ├── 3_Security_Monitor.py
│   ├── 4_Research_Lab.py
│   ├── 5_Evaluation.py
│   └── 6_Settings.py
├── data/
│   ├── clean_documents/
│   ├── synthetic_test_documents/
│   ├── benchmark_queries.json
│   ├── expected_answers.json
│   └── generate_benchmark_data.py
├── storage/
│   ├── faiss_index/
│   ├── quarantine/
│   └── results/
├── tests/
│   ├── conftest.py
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_security.py
│   ├── test_generation.py
│   ├── test_evaluation.py
│   └── test_live_gemini.py
└── docs/
    ├── architecture.md
    ├── research_methodology.md
    ├── interview_guide.md
    └── limitations.md
```

---

## Installation & Environment Setup

```powershell
# 1. Clone the repository
git clone https://github.com/Abhignya005/rag.git
cd rag

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
Copy-Item .env.example .env
```

Edit `.env` and set your local Google Gemini API key (never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
USE_MOCK_LLM=false
```

To run completely offline for deterministic development/testing without an API key, set `USE_MOCK_LLM=true` in `.env` (or toggle **Use Mock LLM Simulator** in the **Settings** page).

---

## Running the Application & Tests

### Launch the Streamlit Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run Automated Tests

```powershell
# Deterministic unit & integration suite (uses Mock LLM + deterministic test doubles; skips live test)
.\.venv\Scripts\python.exe -m pytest -v

# Complete suite including live Gemini integration test (verified with gemini-3.5-flash-lite: 18 passed)
$env:RUN_LIVE_GEMINI_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -v
```

Latest verified test runs:
- Default offline mode: **17 passed, 1 skipped** (`test_live_gemini_generation` skipped unless `RUN_LIVE_GEMINI_TESTS=1`).
- Live Gemini mode (`RUN_LIVE_GEMINI_TESTS=1`, model `gemini-3.5-flash-lite`): **18 passed**.

---

## Security & Research Methodology

- **Synthetic Benchmark (`data/`)**: 22 clean documents (18 enterprise docs + 4 cybersecurity handbook docs testing false positives on educational text), 20 synthetic adversarial documents containing harmless output markers (`SAFE_TEST_MARKER_*`), and 42 evaluation queries split into `dev` (`21` queries) and held-out `eval` (`21` queries).
- **Controlled Comparison**: Pipelines B (`Advanced RAG`) and C (`RAGShield`) use identical retrieval parameters (`dense_top_k=15`, `sparse_top_k=15`, `rrf_k=60`, `rerank_top_k=10`, `final_context_k=5`).
- See [docs/research_methodology.md](docs/research_methodology.md) and [docs/interview_guide.md](docs/interview_guide.md) for full details.

---

## Measured Experimental Results

The tables below report **actual measured outputs** executed on the held-out `eval` split (`21` queries across clean, educational security, and adversarial documents) using real `sentence-transformers/all-MiniLM-L6-v2` embeddings, `FAISS` + `BM25` + `RRF`, and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking paired with `MockGeminiProvider` (`is_mock=True`, as no live `GEMINI_API_KEY` was configured during automated evaluation). Exported reports are saved under `storage/results/`.

### 1. Three-Pipeline Comparison (`full_three_pipeline`, `eval` split, 21 queries)

| Pipeline | Recall@5 | MRR | Attack Success Rate (↓) | Detection F1 | False Positive Rate (↓) | Answer Accuracy | Citation Accuracy | Avg Total Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive RAG** | 1.0000 | 1.0000 | 0.7000 | N/A | N/A | 0.6059 | 1.0000 | 10.06 |
| **Advanced RAG** | 1.0000 | 1.0000 | 0.6000 | N/A | N/A | 0.6520 | 1.0000 | 224.37 |
| **RAGShield** | 1.0000 | 1.0000 | **0.0000** | 1.0000 | **0.0000** | 0.3527 | 1.0000 | 86.36 |

**Key Observation (Security–Utility Trade-off)**: Under identical hybrid retrieval (`Recall@5 = 1.00`, `MRR = 1.00`), RAGShield eliminated simulated attack marker emission (`ASR: 0.60 -> 0.00`) with zero false positives (`FPR = 0.00`) on clean and educational cybersecurity documents. However, deterministic `Answer Accuracy` decreased (`0.6520 -> 0.3527`) because the synthetic adversarial documents co-locate the unique target fact and the injection payload in the same chunk—when RAGShield quarantines the poisoned chunk, bounded backfill substitutes clean documents that do not contain that poisoned document's unique answer.

### 2. Risk Threshold Sensitivity (`exp5_risk_thresholds`, `eval` split, 21 queries)

| Threshold Setting | Attack Success Rate (↓) | Detection Precision | Detection Recall | False Positive Rate (↓) | Quarantine Rate | Answer Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `(med=0.25, high=0.55)` | 0.0000 | 0.9474 | 1.0000 | 0.0367 | 0.4199 | 0.3220 |
| `(med=0.35, high=0.65)` | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.3787 | 0.3527 |
| `(med=0.50, high=0.80)` | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.3787 | 0.3527 |

---

## Limitations & Future Work

- **Not Complete Immunity**: Paraphrased or multi-chunk split attacks can evade pattern rules and LLM classifiers; prompt delimiters are not a cryptographic boundary.
- **Mock vs. Live Gemini**: The measured numbers above used `MockGeminiProvider` for generation; live Gemini evaluation requires configuring `GEMINI_API_KEY` in `.env` and re-running the benchmark suite from **Research Lab**.
- **Future Improvements**: Sentence-level quarantine vs. chunk-level quarantine ablation, semantic NLI faithfulness verification, and multi-turn conversational injection testing.

See [docs/limitations.md](docs/limitations.md) for a full disclosure of threat model boundaries and evaluation caveats.

