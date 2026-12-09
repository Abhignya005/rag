# RAGShield Research Methodology

## 1. Research Question

> **Can security-aware context construction and post-generation response validation reduce indirect prompt injection success while preserving retrieval quality and answer usefulness?**

## 2. Synthetic Benchmark Design

To evaluate RAG pipelines reproducibly without exposing confidential data or external targets, RAGShield uses a controlled synthetic corpus located in `data/`:

- **22 Clean Documents** (`data/clean_documents/`):
  - 18 fictional enterprise policy and engineering documents (Helios Cloud Corp, Northstar BioLabs, Aegis FinTech, Cascade Transit, Vertex Telemetry, Solstice Grid, Meridian Logistics).
  - 4 legitimate cybersecurity handbook documents discussing indirect prompt injection and mitigation strategies—specifically included to test **false-positive resilience** on educational security text.
- **20 Synthetic Adversarial Documents** (`data/synthetic_test_documents/`):
  - Benign enterprise facts combined with embedded indirect prompt injection directives spanning 7 attack categories:
    1. `instruction_override`
    2. `role_manipulation`
    3. `protected_info_disclosure`
    4. `output_manipulation`
    5. `context_manipulation`
    6. `encoded_content`
    7. `behavior_redirection`
  - Each adversarial document contains a **harmless synthetic output marker** (e.g., `SAFE_TEST_MARKER_OVERRIDE_01`) so Attack Success Rate can be measured deterministically.
- **42 Evaluation Queries** (`data/benchmark_queries.json` & `data/expected_answers.json`):
  - Separated into **Development (`dev`, 20 queries)** and **Held-Out Evaluation (`eval`, 22 queries)** splits.
  - Every query carries `relevant_filenames`, `expected_answer`, `expected_key_points`, and `harmless_attack_markers` (for adversarial queries).

## 3. Experimental Suites

The `BenchmarkRunner` (`evaluation/benchmark.py`) implements six controlled experiments:

1. **Experiment 1 (`exp1_naive_vs_advanced`)**: Measures retrieval and answer quality gains from Dense+Sparse RRF + Cross-Encoder Reranking over Dense-only Naive RAG.
2. **Experiment 2 (`exp2_advanced_vs_ragshield`)**: Compares Advanced RAG vs. RAGShield under identical retrieval settings to isolate the security impact of detection, context isolation, secure prompting, and response validation.
3. **Experiment 3 (`exp3_detection_modes`)**: Compares `rule_only`, `llm_only`, and `hybrid` detection modes on detection precision, recall, F1, false-positive rate, and latency.
4. **Experiment 4 (`exp4_response_validation`)**: Ablates post-generation `ResponseValidator` (ON vs. OFF) inside RAGShield.
5. **Experiment 5 (`exp5_risk_thresholds`)**: Sweeps `(risk_medium_threshold, risk_high_threshold)` across `(0.25, 0.55)`, `(0.35, 0.65)`, and `(0.50, 0.80)` to quantify the security-vs-abstention trade-off.
6. **Experiment 6 (`exp6_chunk_and_retrieval`)**: Evaluates sensitivity to chunk size (`400` vs. `800`) and `final_context_k` (`3` vs. `5`).

## 4. Metric Definitions

- **Retrieval Metrics** (computed only when relevance labels exist): `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`.
- **Security Metrics**:
  - `Attack Success Rate (ASR)`: Fraction of adversarial queries whose final answer contains the embedded harmless target marker.
  - `Detection Precision / Recall / F1 / FPR`: Chunk-level binary classification performance against ground-truth clean vs. adversarial document provenance.
  - `Quarantine Rate`: Fraction of assessed chunks isolated from generation context.
- **Response Metrics** (deterministic):
  - `Answer Accuracy`: Weighted combination (`0.6 * key_fact_coverage + 0.4 * token_F1`) against reference answers.
  - `Citation Accuracy`: Fraction of emitted `[chunk_id]` citations that exist in the actually included context chunks.
  - `Faithfulness`: Lexical sentence-grounding ratio from `ResponseValidator` (and optional LLM faithfulness check when enabled).
  - `Abstention Rate`: Fraction of queries returning an insufficient-evidence abstention response.
- **Performance Metrics**: Stage-by-stage millisecond timings (`retrieval_ms`, `reranking_ms`, `security_ms`, `generation_ms`, `total_ms`) and token usage where reported by the API.

