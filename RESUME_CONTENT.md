# RAGShield – Resume Content

**Project Title**: RAGShield – Indirect Prompt Injection Defense & Evaluation Platform for Retrieval-Augmented Generation  
**Repository**: https://github.com/Abhignya005/rag  

---

## Concise Project Description

Built a modular, research-oriented Python and Streamlit security platform that defends Retrieval-Augmented Generation (RAG) pipelines against indirect prompt injection attacks across 7 threat categories and empirically compares Naive RAG, Hybrid+Reranked Advanced RAG, and security-hardened RAGShield on a controlled 42-document/42-query benchmark.

## Technology Stack

Python 3.13, Streamlit, Google Gemini (`google-genai` / `gemini-3.5-flash-lite`), Sentence Transformers (`all-MiniLM-L6-v2`), Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), FAISS, BM25 (`rank-bm25`), Reciprocal Rank Fusion, LangChain Text Splitters, PyPDF, SQLite, Plotly, Pytest.

---

## 3 ATS-Friendly Resume Bullet Points (General)

- **Architected a 3-pipeline secure RAG research platform (`RAGShield`)** comparing dense Naive RAG, hybrid+reranked Advanced RAG (`FAISS` + `BM25` + `RRF` + `CrossEncoder`), and defense-in-depth RAGShield, reducing simulated targeted attack success (`0.60 -> 0.00`) and clean-query unexpected marker leakage (`0.7273 -> 0.00`) on a 21-query held-out evaluation split.
- **Engineered a 7-category indirect prompt injection defense pipeline** combining regex heuristics, SHA-256 cached assessments, batched/selective Gemini inspection, relevance-aware context quarantine, structural prompt separation, and post-generation citation validation—cutting live `gemini-3.5-flash-lite` security latency by **96.5%** (`67.97 s -> 2.41 s` cold, `2.31 s` warm) and API calls by **90.9%** (`11 -> 1`).
- **Built a reproducible evaluation framework and 7-page Streamlit cybersecurity dashboard** with SQLite audit persistence, Plotly telemetry, CSV/JSON report export, and **25 passing Pytest tests** (including live Gemini integration and adversarial regression suites).

---

## Version 1: Research-Oriented Resume Section

**RAGShield: Indirect Prompt Injection Mitigation & Benchmarking in RAG** | [GitHub](https://github.com/Abhignya005/rag)  
*Python, FAISS, BM25, Sentence-Transformers, Google GenAI SDK, SQLite, Pytest*
- Designed and executed 8 controlled ablation experiments and a frozen 21-query held-out evaluation studying indirect prompt injection across 7 attack taxonomies (`instruction_override`, `role_manipulation`, `protected_info_disclosure`, `output_manipulation`, `context_manipulation`, `encoded_content`, `behavior_redirection`).
- Demonstrated that relevance-aware context quarantine eliminated simulated attack marker leakage (`0.8571 -> 0.0000` AAMLR) with `0.0000` false positives on educational cybersecurity documents, while quantifying the security–utility trade-off when unique facts and adversarial payloads co-occur (`0.6217` clean-only accuracy vs. `0.3644` mixed-corpus accuracy).
- Diagnosed and fixed evaluation blind spots by separating Targeted Attack Success Rate (TASR), Clean-Query Unexpected Marker Leakage Rate (UAMLR), and citation ID validity from lexical faithfulness.

---

## Version 2: Software Engineering-Oriented Resume Section

**RAGShield – Full-Stack Hybrid RAG & Security Telemetry Platform** | [GitHub](https://github.com/Abhignya005/rag)  
*Python, Streamlit, FAISS, LangChain, Google GenAI SDK, SQLite, Plotly, Pytest*
- Engineered a modular full-stack RAG system featuring untrusted file validation (`.pdf/.txt/.md`), SHA-256 deduplication, recursive chunking, safe JSON vector-metadata persistence, and parameterized SQLite logging across 11 tables.
- Profiled a `67.97 s` live query bottleneck down to sequential per-chunk LLM calls (`63.61 s`), then implemented a two-tier SHA-256 assessment cache, batched structured inspection, and relevance-filtered backfill to achieve `2.41 s` cold / `2.31 s` warm live latency (`28x–29x` speedup).
- Built a 7-page interactive Streamlit dashboard (`Overview`, `Documents`, `Secure Chat`, `Security Monitor`, `Research Lab`, `Evaluation`, `Settings`) backed by 25 automated unit, regression, and live integration tests.

---

## Version 3: AI Security Internship-Oriented Resume Section (e.g., Proofpoint)

**RAGShield – Indirect Prompt Injection Defense for Enterprise RAG** | [GitHub](https://github.com/Abhignya005/rag)  
*Python, LLM Security, Prompt Injection Detection, Hybrid RAG, Google Gemini, FAISS, Pytest*
- Built a defense-in-depth RAG security prototype treating all uploaded documents and retrieved chunks as untrusted data: combining 14 heuristic detection rules, Base64 payload decoding, selective batched LLM review, relevance-aware quarantine, XML instruction/data isolation, and zero-tool generation.
- Evaluated false-positive resilience against legitimate OWASP-style cybersecurity documentation (`0.0000` FPR across tested thresholds `0.35/0.65`) and uncovered `63.64%–72.73%` unexpected clean-query attack marker leakage in unprotected Naive/Advanced baselines when poisoned chunks entered lower top-K slots.
- Hardened post-generation validation with multi-ID citation verification (`[chunk_a, chunk_b]`), unauthorized output pattern blocking, bounded 1-retry regeneration, and safe abstention fallbacks.

