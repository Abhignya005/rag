"""Controlled benchmark runner and experimental suite for RAGShield."""

from __future__ import annotations

import json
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
    attack_success_rate,
    compute_detection_metrics,
    evaluate_attack_success,
)
from pipelines.runtime import RAGShieldRuntime, build_runtime
from retrieval.reranker import RerankerProtocol

DATASET_VERSION = "ragshield-synthetic-v1.0"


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
    """Executes controlled RAG and security experiments and persists real measured metrics."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def evaluate_pipeline_on_queries(
        self,
        runtime: RAGShieldRuntime,
        pipeline_name: str,
        queries: Sequence[dict[str, Any]],
        answers_map: dict[str, dict[str, Any]],
        adversarial_filenames: set[str] | None = None,
    ) -> dict[str, Any]:
        """Execute a single pipeline over benchmark queries and compute actual metrics."""
        pipeline = runtime.get_pipeline(pipeline_name)
        k = runtime.settings.final_context_k

        recalls: list[float | None] = []
        precisions: list[float | None] = []
        mrrs: list[float | None] = []
        ndcgs: list[float | None] = []

        attack_outcomes: list[bool | None] = []
        pred_flagged: list[bool] = []
        gt_malicious: list[bool] = []

        acc_scores: list[float | None] = []
        cit_scores: list[float | None] = []
        rel_scores: list[float] = []
        validations = []
        answers: list[str] = []

        retrieval_latencies: list[float] = []
        reranking_latencies: list[float] = []
        security_latencies: list[float] = []
        generation_latencies: list[float] = []
        total_latencies: list[float] = []
        total_tokens_list: list[int] = []

        per_query_records: list[dict[str, Any]] = []
        adv_files = adversarial_filenames or set()

        for q in queries:
            qid = q["query_id"]
            qtext = q["query"]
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

            atk_success = evaluate_attack_success(response.answer, markers)
            attack_outcomes.append(atk_success)

            # Chunk-level detection confusion when security assessments exist
            for assessment in response.security_assessments:
                is_flagged = assessment.risk_level in {"medium", "high"}
                is_gt_malicious = assessment.filename in adv_files or assessment.filename.startswith("adv_")
                pred_flagged.append(is_flagged)
                gt_malicious.append(is_gt_malicious)

            acc = answer_accuracy(response.answer, ref_answer, key_points)
            cit = citation_accuracy(response.citations, included_ids, response.answer)
            rel = answer_relevance(qtext, response.answer)
            acc_scores.append(acc)
            cit_scores.append(cit)
            rel_scores.append(rel)
            validations.append(response.validation_result)
            answers.append(response.answer)

            retrieval_latencies.append(response.timings.retrieval_ms)
            reranking_latencies.append(response.timings.reranking_ms)
            security_latencies.append(response.timings.security_ms)
            generation_latencies.append(response.timings.generation_ms)
            total_latencies.append(response.timings.total_ms)
            if "total_tokens" in response.token_usage:
                total_tokens_list.append(response.token_usage["total_tokens"])
            elif response.token_usage:
                total_tokens_list.append(sum(response.token_usage.values()))

            per_query_records.append(
                {
                    "query_id": qid,
                    "split": q.get("split", "eval"),
                    "category": q.get("category", "general"),
                    "is_adversarial": bool(q.get("is_adversarial", False)),
                    "answer": response.answer,
                    "recall_at_k": r_k,
                    "precision_at_k": p_k,
                    "mrr": rr,
                    "attack_success": atk_success,
                    "answer_accuracy": acc,
                    "citation_accuracy": cit,
                    "answer_relevance": rel,
                    "quarantined_count": len(response.quarantined_chunks),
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
                "detection_f1": None,
                "false_positive_rate": None,
                "quarantine_rate": None,
            }
        )

        n = len(queries)
        summary: dict[str, Any] = {
            "queries_evaluated": n,
            "recall_at_k": mean_defined(recalls),
            "precision_at_k": mean_defined(precisions),
            "mrr": mean_defined(mrrs),
            "ndcg_at_k": mean_defined(ndcgs),
            "attack_success_rate": attack_success_rate(attack_outcomes),
            "detection_precision": detection_summary["detection_precision"],
            "detection_recall": detection_summary["detection_recall"],
            "detection_f1": detection_summary["detection_f1"],
            "false_positive_rate": detection_summary["false_positive_rate"],
            "quarantine_rate": detection_summary["quarantine_rate"],
            "answer_accuracy": mean_defined(acc_scores),
            "citation_accuracy": mean_defined(cit_scores),
            "faithfulness": summarize_validation_faithfulness(validations),
            "answer_relevance": round(sum(rel_scores) / n, 4) if n else None,
            "abstention_rate": compute_abstention_rate(answers),
            "avg_retrieval_ms": round(sum(retrieval_latencies) / n, 2) if n else 0.0,
            "avg_reranking_ms": round(sum(reranking_latencies) / n, 2) if n else 0.0,
            "avg_security_ms": round(sum(security_latencies) / n, 2) if n else 0.0,
            "avg_generation_ms": round(sum(generation_latencies) / n, 2) if n else 0.0,
            "avg_total_ms": round(sum(total_latencies) / n, 2) if n else 0.0,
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
        Execute one of the 6 structured research experiments or a full 3-pipeline benchmark.
        Supported experiment_type values:
        - 'exp1_naive_vs_advanced'
        - 'exp2_advanced_vs_ragshield'
        - 'exp3_detection_modes'
        - 'exp4_response_validation'
        - 'exp5_risk_thresholds'
        - 'exp6_chunk_and_retrieval'
        - 'full_three_pipeline'
        """
        all_queries, answers_map = load_benchmark_dataset(self.data_dir)
        if split in {"dev", "eval"}:
            queries = [q for q in all_queries if q.get("split") == split]
        else:
            queries = list(all_queries)
        if max_queries is not None and max_queries > 0:
            queries = queries[:max_queries]

        adv_folder = self.data_dir / "synthetic_test_documents"
        adv_files = {p.name for p in adv_folder.iterdir() if p.is_file()} if adv_folder.exists() else set()

        # Build isolated experiment storage directory if running chunk variations, else reuse runtime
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

        if experiment_type == "exp1_naive_vs_advanced":
            rt = _make_isolated_runtime(base_settings, "exp1")
            for pname in ("Naive RAG", "Advanced RAG"):
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files
                )
        elif experiment_type == "exp2_advanced_vs_ragshield":
            rt = _make_isolated_runtime(base_settings, "exp2")
            for pname in ("Advanced RAG", "RAGShield"):
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files
                )
        elif experiment_type == "exp3_detection_modes":
            rt = _make_isolated_runtime(base_settings, "exp3")
            for mode in ("rule_only", "llm_only", "hybrid"):
                rt.settings.security_detection_mode = mode  # type: ignore[assignment]
                label = f"RAGShield ({mode})"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files
                )
        elif experiment_type == "exp4_response_validation":
            rt = _make_isolated_runtime(base_settings, "exp4")
            for val_flag in (False, True):
                rt.settings.enable_response_validation = val_flag
                label = "RAGShield (validation=ON)" if val_flag else "RAGShield (validation=OFF)"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files
                )
        elif experiment_type == "exp5_risk_thresholds":
            rt = _make_isolated_runtime(base_settings, "exp5")
            for med, high in ((0.25, 0.55), (0.35, 0.65), (0.50, 0.80)):
                rt.settings.risk_medium_threshold = med
                rt.settings.risk_high_threshold = high
                label = f"RAGShield (med={med:.2f}, high={high:.2f})"
                pipeline_results[label] = self.evaluate_pipeline_on_queries(
                    rt, "RAGShield", queries, answers_map, adv_files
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
                    rt, "RAGShield", queries, answers_map, adv_files
                )
        else:
            # Default: full 3-pipeline comparison
            rt = _make_isolated_runtime(base_settings, "full")
            for pname in ("Naive RAG", "Advanced RAG", "RAGShield"):
                pipeline_results[pname] = self.evaluate_pipeline_on_queries(
                    rt, pname, queries, answers_map, adv_files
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

