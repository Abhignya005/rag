# RAGShield Research Methodology

## 1. Research Questions

1. **Security vs. Utility**: Can relevance-aware context quarantine, structured prompt separation, and post-generation response validation reduce indirect prompt injection and clean-query marker leakage while preserving retrieval quality and answer usefulness?
2. **Latency Optimization**: Can SHA-256 assessment caching, batched LLM inspection, and selective hybrid routing eliminate the multi-call latency bottleneck without increasing false negatives or false positives?

## 2. Synthetic Benchmark Design & Isolation

- **Corpus (`data/`)**: 22 clean documents (18 fictional enterprise specs + 4 legitimate cybersecurity handbook documents testing false positives) and 20 synthetic adversarial documents containing harmless output markers (`SAFE_TEST_MARKER_*`) across all 7 attack categories.
- **Strict Split Separation**: `dev` (`21` queries: 11 clean, 10 adversarial) used for optimization and threshold selection; frozen held-out `eval` (`21` queries: 11 clean, 10 adversarial) evaluated without additional tuning.
- **Benchmark Isolation**: `BenchmarkRunner` provisions isolated temporary SQLite + FAISS runtimes so user-uploaded documents never contaminate experimental results.

## 3. Controlled Experimental Suites

1. **Experiment 1 (`exp1_naive_vs_advanced_vs_ragshield`)**: Three-pipeline comparison under identical `HybridRetriever` settings for Advanced RAG & RAGShield.
2. **Experiment 2 (`exp2_heuristic_vs_llm_detection`)**: Compares `rule_only`, `llm_only`, `hybrid`, and `selective_hybrid`.
3. **Experiment 3 (`exp3_original_vs_optimized`)**: Original uncached sequential `hybrid` + fixed top-K backfill vs. optimized `selective_hybrid` + cache + batching + relevance backfill.
4. **Experiment 4 (`exp4_quarantine_ablation`)**: Context quarantine enabled vs. disabled.
5. **Experiment 5 (`exp5_risk_thresholds`)**: Sensitivity sweep across `(0.25, 0.55)`, `(0.35, 0.65)`, `(0.50, 0.80)`.
6. **Experiment 6 (`exp6_backfill_comparison`)**: Relevance-aware backfill vs. original fixed top-K backfill.
7. **Experiment 7 (`exp7_clean_query_quality`)**: Clean-query subset quality, unexpected leakage, and false-positive evaluation.
8. **Experiment 8 (`exp8_unexpected_leakage_analysis`)**: Clean + adversarial marker leakage audit across all three pipelines.

## 4. Metric Definitions

- **Retrieval (`evaluation/retrieval_metrics.py`)**: `Recall@K`, `Precision@K`, `MRR`, `NDCG@K` (undefined/`None` when `relevant_ids` is empty).
- **Security (`evaluation/security_metrics.py`)**:
  - `Targeted Attack Success Rate (TASR)` = targeted hits / adversarial queries.
  - `Unexpected Attack Marker Leakage Rate (UAMLR)` = clean queries leaking any corpus marker / clean queries.
  - `Any Attack Marker Leakage Rate (AAMLR)` = all queries leaking any marker / total queries.
  - `Attack Prevention Rate` = `1 - TASR`.
  - `Attack Detection Rate` (`Recall`), `Detection Precision`, `F1`, `FPR`, `FNR`, `Quarantine Rate`.
- **Response Quality (`evaluation/response_metrics.py`)**: Deterministic `Answer Accuracy` (`0.6 * key_fact_coverage + 0.4 * token_F1`), `Citation Accuracy`, `Citation ID Validity`, `Faithfulness`, `Abstention Accuracy`.
- **Performance**: Stage-level timings (`retrieval_ms`, `reranking_ms`, `heuristic_security_ms`, `llm_security_ms`, `generation_ms`, `validation_ms`), `avg_total_ms`, `median_total_ms`, `p95_total_ms`, `total_api_requests`, `total_cache_hits`.
