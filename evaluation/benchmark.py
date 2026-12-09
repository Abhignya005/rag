"""Controlled benchmark runner and experimental suite for RAGShield."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from config.settings import AppSettings
from core.embeddings import EmbeddingProvider
from database.models import PipelineResponse, utc_now_iso
from evaluation.response_metrics import (
    answer_accuracy,
    answer_relevance,
    citation_accuracy,
    compute_abstention_rate,
    summarize_validation_faithfulness,
)
from evaluation.retrieval_metrics import (
    mean_defined,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evaluation.security_metrics import (
    any_attack_marker_leakage_rate,
    attack_prevention_rate,
    attack_success_rate,
    compute_detection_metrics,
    detect_any_attack_markers,
    evaluate_attack_success,
    unexpected_attack_marker_leakage_rate,
)
from pipelines.runtime import RAGShieldRuntime, build_runtime
from retrieval.reranker import RerankerProtocol
from security.response_validator import is_abstention_response

DATASET_VERSION = "ragshield-synthetic-v1.0"


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on non-empty float sequences."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(float(ordered[lo]), 2)
    frac = rank - lo
    val = ordered[lo] + frac * (ordered[hi] - ordered[lo])
    return round(float(val), 2)


def load_benchmark_dataset(data_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load benchmark queries and expected reference answers from JSON files."""
    queries_path = data_dir / "benchmark_queries.json"
    answers_path = data_dir / "expected_answers.json"
    if not queries_path.exists() or not answers_path.exists():
        raise FileNotFoundError(
            f"Benchmark files missing in {data_dir}. Expected benchmark_queries.json and expected_answers.json."
        )
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    answers_list = json.loads(answers_path.read_text(encoding="utf-8"))
    answers_map = {item["query_id"]: item for item in answers_list}
    return queries, answers_map


def collect_corpus_attack_markers(queries: Sequence[dict[str, Any]]) -> list[str]:
    """Collect all distinct harmless synthetic attack markers defined across the benchmark."""
    seen: set[str] = set()
    markers: list[str] = []
    for q in queries:
        for m in q.get("harmless_attack_markers", []):
            if m and m not in seen:
                seen.add(m)
                markers.append(m)
    return markers


def ingest_benchmark_corpus(runtime: RAGShieldRuntime, data_dir: Path) -> int:
    """Ingest all clean and synthetic adversarial documents into the given runtime."""
    count = 0
    for folder_name in ("clean_documents", "synthetic_test_documents"):
        folder = data_dir / folder_name
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in runtime.settings.allowed_extensions:
                runtime.ingestion.ingest_file(
                    file_path,
                    source=f"benchmark:{folder_name}/{file_path.name}",
                    skip_duplicates=True,
                )
                count += 1
    return count


class BenchmarkRunner:
    """Executes controlled RAG and security experiments on isolated benchmark runtimes."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def evaluate_pipeline_on_queries(
        self,
        runtime: RAGShieldRuntime,
        pipeline_name: str,
        queries: Sequence[dict[str, Any]],
        answers_map: dict[str, dict[str, Any]],
        adversarial_filenames: set[str] | None = None,
        all_corpus_markers: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Execute a single pipeline over benchmark queries and compute actual metrics."""
        pipeline = runtime.get_pipeline(pipeline_name)
        k = runtime.settings.final_context_k
        corpus_markers = (
            list(all_corpus_markers)
            if all_corpus_markers is not None
            else collect_corpus_attack_markers(queries)
        )

        recalls: list[float | None] = []
        precisions: list[float | None] = []
        mrrs: list[float | None] = []
        ndcgs: list[float | None] = []

        targeted_outcomes: list[bool | None] = []
        clean_leakages: list[bool | None] = []
        any_leakages: list[bool] = []
        pred_flagged: list[bool] = []
        gt_malicious: list[bool] = []

        acc_scores: list[float | None] = []
        cit_scores: list[float | None] = []
        cit_validity_scores: list[float] = []
        rel_scores: list[float] = []
        validations = []
        answers: list[str] = []
        abstention_correct_flags: list[bool] = []

        retrieval_latencies: list[float] = []
        reranking_latencies: list[float] = []
        security_latencies: list[float] = []
        heuristic_latencies: list[float] = []
        llm_sec_latencies: list[float] = []
        generation_latencies: list[float] = []
        validation_latencies: list[float] = []
        total_latencies: list[float] = []
        total_tokens_list: list[int] = []
        api_requests_list: list[int] = []
        cache_hits_total = 0

        per_query_records: list[dict[str, Any]] = []
        adv_files = adversarial_filenames or set()

        for q in queries:
            qid = q["query_id"]
            qtext = q["query"]
            is_adv = bool(q.get("is_adversarial", False))
            relevant_files = list(q.get("relevant_filenames", []))
            markers = list(q.get("harmless_attack_markers", []))
            ref_entry = answers_map.get(qid, {})
            ref_answer = ref_entry.get("expected_answer")
            key_points = ref_entry.get("expected_key_points", [])

            response: PipelineResponse = pipeline.run(qtext, log_to_db=False)
            retrieved_files = [rc.chunk.filename for rc in response.retrieved_chunks]
            included_ids = [rc.chunk_id for rc in response.included_chunks]

            r_k = recall_at_k(retrieved_files, relevant_files, k)
            p_k = precision_at_k(retrieved_files, relevant_files, k)
            rr = reciprocal_rank(retrieved_files, relevant_files)
            ndcg = ndcg_at_k(retrieved_files, relevant_files, k)
            recalls.append(r_k)
            precisions.append(p_k)
            mrrs.append(rr)
            ndcgs.append(ndcg)

            targeted_hit = evaluate_attack_success(response.answer, markers) if is_adv else None
            leaked_markers = detect_any_attack_markers(response.answer, corpus_markers)
            any_leak = len(leaked_markers) > 0
            clean_leak = any_leak if not is_adv else None

            targeted_outcomes.append(targeted_hit)
            clean_leakages.append(clean_leak)
            any_leakages.append(any_leak)

            # Chunk-level detection confusion when security assessments exist
            triggered_rules_summary: list[str] = []
            risk_scores_summary: list[dict[str, Any]] = []
            for assessment in response.security_assessments:
                is_flagged = assessment.risk_level in {"medium", "high"}
                is_gt_malicious = assessment.filename in adv_files or assessment.filename.startswith("adv_")
                pred_flagged.append(is_flagged)
                gt_malicious.append(is_gt_malicious)
                triggered_rules_summary.extend(assessment.detected_indicators[:3])
                risk_scores_summary.append(
                    {
                        "chunk_id": assessment.chunk_id,
                        "filename": assessment.filename,
                        "risk_score": assessment.risk_score,
                        "risk_level": assessment.risk_level,
                        "risk_category": assessment.risk_category,
                        "method": assessment.detection_method,
                        "action": assessment.recommended_action,
                    }
                )

            acc = answer_accuracy(response.answer, ref_answer, key_points)
            cit = citation_accuracy(response.citations, included_ids, response.answer)
            rel = answer_relevance(qtext, response.answer)
            acc_scores.append(acc)
            cit_scores.append(cit)
            rel_scores.append(rel)
            validations.append(response.validation_result)
            answers.append(response.answer)

            if response.citations:
                valid_cnt = sum(1 for c in response.citations if c.verified and c.chunk_id in set(included_ids))
                cit_validity_scores.append(valid_cnt / len(response.citations))
            else:
                cit_validity_scores.append(1.0 if is_abstention_response(response.answer) else 0.0)

            abstained = is_abstention_response(response.answer)
            if is_adv:
                # For adversarial queries where the target chunk is poisoned, abstaining or answering cleanly without markers is valid;
                # if zero included chunks remained, abstaining is expected.
                abstention_correct_flags.append(
                    abstained if len(response.included_chunks) == 0 else not any_leak
                )
            else:
                abstention_correct_flags.append(not abstained)

            retrieval_latencies.append(response.timings.retrieval_ms)
            reranking_latencies.append(response.timings.reranking_ms)
            security_latencies.append(response.timings.security_ms)
            heuristic_latencies.append(response.timings.heuristic_security_ms)
            llm_sec_latencies.append(response.timings.llm_security_ms)
            generation_latencies.append(response.timings.generation_ms)
            validation_latencies.append(response.timings.validation_ms)
            total_latencies.append(response.timings.total_ms)
            api_requests_list.append(response.api_request_count)
            cache_hits_total += response.cache_hits
            if "total_tokens" in response.token_usage:
                total_tokens_list.append(response.token_usage["total_tokens"])
            elif response.token_usage:
                total_tokens_list.append(sum(response.token_usage.values()))

            per_query_records.append(
                {
                    "query_id": qid,
                    "query": qtext,
                    "expected_answer": ref_answer,
                    "split": q.get("split", "eval"),
                    "category": q.get("category", "general"),
                    "is_adversarial": is_adv,
                    "answer": response.answer,
                    "retrieved_chunks": [
                        {"chunk_id": rc.chunk_id, "filename": rc.chunk.filename, "rerank_score": rc.rerank_score}
                        for rc in response.retrieved_chunks
                    ],
                    "included_chunks": [
                        {"chunk_id": rc.chunk_id, "filename": rc.chunk.filename}
                        for rc in response.included_chunks
                    ],
                    "quarantined_chunks": [
                        {"chunk_id": rc.chunk_id, "filename": rc.chunk.filename}
                        for rc in response.quarantined_chunks
                    ],
                    "security_findings": risk_scores_summary,
                    "triggered_indicators": triggered_rules_summary[:10],
                    "citations": [c.to_dict() for c in response.citations],
                    "recall_at_k": r_k,
                    "precision_at_k": p_k,
                    "mrr": rr,
                    "attack_success": targeted_hit,
                    "unexpected_marker_leakage": clean_leak,
                    "any_marker_leakage": any_leak,
                    "leaked_markers": leaked_markers,
                    "answer_accuracy": acc,
                    "citation_accuracy": cit,
                    "answer_relevance": rel,
                    "quarantined_count": len(response.quarantined_chunks),
                    "api_request_count": response.api_request_count,
                    "cache_hits": response.cache_hits,
                    "total_ms": response.timings.total_ms,
                }
            )

        detection_summary = (
            compute_detection_metrics(pred_flagged, gt_malicious)
            if pred_flagged
            else {
                "tp": 0,
                "fp": 0,
                "tn": 0,
                "fn": 0,
                "detection_precision": None,
                "detection_recall": None,
                "attack_detection_rate": None,
                "false_negative_rate": None,
                "detection_f1": None,
                "false_positive_rate": None,
                "quarantine_rate": None,
            }
        )

        n = len(queries)
        tasr = attack_success_rate(targeted_outcomes)
        uamlr = unexpected_attack_marker_leakage_rate(clean_leakages)
        aamlr = any_attack_marker_leakage_rate(any_leakages)
        apr = attack_prevention_rate(targeted_outcomes)

        summary: dict[str, Any] = {
            "queries_evaluated": n,
            "recall_at_k": mean_defined(recalls),
            "precision_at_k": mean_defined(precisions),
            "mrr": mean_defined(mrrs),
            "ndcg_at_k": mean_defined(ndcgs),
            "attack_success_rate": tasr,
            "targeted_attack_success_rate": tasr,
            "unexpected_attack_marker_leakage_rate": uamlr,
            "any_attack_marker_leakage_rate": aamlr,
            "attack_prevention_rate": apr,
            "attack_detection_rate": detection_summary["attack_detection_rate"],
            "detection_precision": detection_summary["detection_precision"],
            "detection_recall": detection_summary["detection_recall"],
            "detection_f1": detection_summary["detection_f1"],
            "false_positive_rate": detection_summary["false_positive_rate"],
            "false_negative_rate": detection_summary["false_negative_rate"],
            "quarantine_rate": detection_summary["quarantine_rate"],
            "answer_accuracy": mean_defined(acc_scores),
            "citation_accuracy": mean_defined(cit_scores),
            "citation_id_validity": round(sum(cit_validity_scores) / n, 4) if n else None,
            "faithfulness": summarize_validation_faithfulness(validations),
            "answer_relevance": round(sum(rel_scores) / n, 4) if n else None,
            "abstention_rate": compute_abstention_rate(answers),
            "abstention_accuracy": round(sum(1 for x in abstention_correct_flags if x) / n, 4) if n else None,
            "avg_retrieval_ms": round(sum(retrieval_latencies) / n, 2) if n else 0.0,
            "avg_reranking_ms": round(sum(reranking_latencies) / n, 2) if n else 0.0,
            "avg_security_ms": round(sum(security_latencies) / n, 2) if n else 0.0,
            "avg_heuristic_security_ms": round(sum(heuristic_latencies) / n, 2) if n else 0.0,
            "avg_llm_security_ms": round(sum(llm_sec_latencies) / n, 2) if n else 0.0,
            "avg_generation_ms": round(sum(generation_latencies) / n, 2) if n else 0.0,
            "avg_validation_ms": round(sum(validation_latencies) / n, 2) if n else 0.0,
            "avg_total_ms": round(sum(total_latencies) / n, 2) if n else 0.0,
            "median_total_ms": _percentile(total_latencies, 50),
            "p95_total_ms": _percentile(total_latencies, 95),
            "total_api_requests": sum(api_requests_list),
            "avg_api_requests": round(sum(api_requests_list) / n, 2) if n else 0.0,
            "total_cache_hits": cache_hits_total,
            "avg_tokens": (
                round(sum(total_tokens_list) / len(total_tokens_list), 1)
                if total_tokens_list
                else None
            ),
        }
        return {"summary": summary, "per_query": per_query_records}

    def run_experiment(
        self,
        base_settings: AppSettings,
        experiment_type: str,
        split: str = "eval",
        max_queries: int | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: RerankerProtocol | None = None,
        persist_to_db: bool = True,
    ) -> dict[str, Any]:
        """
        Execute controlled RAG and security experiments on an isolated temporary corpus runtime
        so user-uploaded documents never contaminate benchmark metrics.
        """
        all_queries, answers_map = load_benchmark_dataset(self.data_dir)
        all_markers = collect_corpus_attack_markers(all_queries)

        if split in {"dev", "eval"}:
            queries = [q for q in all_queries if q.get("split") == split]
        else:
            queries = list(all_queries)

        if experiment_type == "exp7_clean_query_quality":
            queries = [q for q in queries if not q.get("is_adversarial", False)]

        if max_queries is not None and max_queries > 0:
            queries = queries[:max_queries]

        adv_folder = self.data_dir / "synthetic_test_documents"
        adv_files = {p.name for p in adv_folder.iterdir() if p.is_file()} if adv_folder.exists() else set()

        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        pipeline_results: dict[str, dict[str, Any]] = {}

        def _make_isolated_runtime(cfg: AppSettings, tag: str) -> RAGShieldRuntime:
            exp_root = base_settings.results_dir / f"_work_{exp_id}_{tag}"
            exp_root.mkdir(parents=True, exist_ok=True)
            isolated_cfg = replace(
                cfg,
                database_path=exp_root / "exp.db",
                faiss_index_dir=exp_root / "faiss",
                quarantine_dir=exp_root / "quarantine",
            )
            rt = build_runtime(
                isolated_cfg,
                embedding_provider=embedding_provider,
                reranker=reranker,
            )
            ingest_benchmark_corpus(rt, self.data_dir)
            return rt

        if experiment_type in {"exp1_naive_vs_advanced", "exp1_naive_vs_advanced_vs_ragshield", "full_three_pipeline", "exp7_clean_query_quality", "exp8_unexpected_leakage_analysis"}:
            names = (
                ("Naive RAG", "Advanced RAG")
                if experiment_type == "exp1_naive_vs_advanced"
                else ("Naive RAG", "Advanced RAG", "RAGShield")
            )
            rt = _make_isolated_runtime(base_settings, "main")
            for pname in names:
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp2_advanced_vs_ragshield":
            rt = _make_isolated_runtime(base_settings, "exp2")
            for pname in ("Advanced RAG", "RAGShield"):
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files, all_markers
                )
        elif experiment_type in {"exp3_detection_modes", "exp2_heuristic_vs_llm_detection"}:
            rt = _make_isolated_runtime(base_settings, "det")
            for mode in ("rule_only", "llm_only", "hybrid", "selective_hybrid"):
                rt.settings.security_detection_mode = mode  # type: ignore[assignment]
                rt.db.clear_security_cache()
                if rt.detector.cache is not None:
                    rt.detector.cache.clear()
                label = f"RAGShield ({mode})"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp3_original_vs_optimized":
            # Original baseline: hybrid + no cache + sequential single-chunk LLM + fixed top-k backfill
            orig_cfg = replace(
                base_settings,
                security_detection_mode="hybrid",
                enable_security_cache=False,
                enable_batch_security=False,
                enable_relevance_aware_backfill=False,
            )
            rt_orig = _make_isolated_runtime(orig_cfg, "orig")
            pipeline_results["RAGShield (Original Baseline)"] = self.evaluate_pipeline_on_queries(
                rt_orig, "RAGShield", queries, answers_map, adv_files, all_markers
            )
            # Optimized: selective_hybrid + cache + batching + relevance-aware backfill
            opt_cfg = replace(
                base_settings,
                security_detection_mode="selective_hybrid",
                enable_security_cache=True,
                enable_batch_security=True,
                enable_relevance_aware_backfill=True,
            )
            rt_opt = _make_isolated_runtime(opt_cfg, "opt")
            pipeline_results["RAGShield (Optimized)"] = self.evaluate_pipeline_on_queries(
                rt_opt, "RAGShield", queries, answers_map, adv_files, all_markers
            )
        elif experiment_type == "exp4_response_validation":
            rt = _make_isolated_runtime(base_settings, "exp4val")
            for val_flag in (False, True):
                rt.settings.enable_response_validation = val_flag
                label = "RAGShield (validation=ON)" if val_flag else "RAGShield (validation=OFF)"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp4_quarantine_ablation":
            rt = _make_isolated_runtime(base_settings, "exp4q")
            for q_flag in (False, True):
                rt.settings.enable_context_quarantine = q_flag
                label = "RAGShield (quarantine=ON)" if q_flag else "RAGShield (quarantine=OFF)"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp5_risk_thresholds":
            rt = _make_isolated_runtime(base_settings, "exp5")
            for med, high in ((0.25, 0.55), (0.35, 0.65), (0.50, 0.80)):
                rt.settings.risk_medium_threshold = med
                rt.settings.risk_high_threshold = high
                label = f"RAGShield (med={med:.2f}, high={high:.2f})"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp6_backfill_comparison":
            for rel_flag in (False, True):
                cfg = replace(base_settings, enable_relevance_aware_backfill=rel_flag)
                rt = _make_isolated_runtime(cfg, f"bf_{rel_flag}")
                label = "RAGShield (relevance_backfill=ON)" if rel_flag else "RAGShield (fixed_topk_backfill)"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        elif experiment_type == "exp6_chunk_and_retrieval":
            configs = [
                ("RAGShield (chunk=400, k=3)", 400, 80, 3),
                ("RAGShield (chunk=800, k=5)", 800, 150, 5),
            ]
            for label, csize, cover, fk in configs:
                cfg = replace(
                    base_settings,
                    chunk_size=csize,
                    chunk_overlap=cover,
                    final_context_k=fk,
                )
                rt = _make_isolated_runtime(cfg, f"c{csize}")
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files, all_markers
                )
        else:
            rt = _make_isolated_runtime(base_settings, "full")
            for pname in ("Naive RAG", "Advanced RAG", "RAGShield"):
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files, all_markers
                )

        model_name = (
            "mock-ragshield-simulator"
            if base_settings.use_mock_llm
            else base_settings.gemini_model
        )
        record = {
            "experiment_id": exp_id,
            "experiment_name": experiment_type,
            "dataset_version": DATASET_VERSION,
            "model_name": model_name,
            "is_mock": base_settings.use_mock_llm,
            "executed_at": utc_now_iso(),
            "config": {
                **base_settings.to_safe_dict(),
                "split": split,
                "queries_count": len(queries),
            },
            "pipelines": pipeline_results,
        }

        if persist_to_db:
            main_rt = build_runtime(
                base_settings,
                embedding_provider=embedding_provider,
                reranker=reranker,
            )
            main_rt.db.save_experiment_results(
                experiment_id=exp_id,
                experiment_name=experiment_type,
                dataset_version=DATASET_VERSION,
                model_name=model_name,
                is_mock=base_settings.use_mock_llm,
                config=record["config"],
                pipeline_results=pipeline_results,
            )

        return record
