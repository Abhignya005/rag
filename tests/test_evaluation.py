"""Tests for evaluation metrics, zero-denominator handling, DB logging, and benchmark exports."""

from __future__ import annotations

from pathlib import Path

from database.db_manager import DatabaseManager
from evaluation.benchmark import BenchmarkRunner
from evaluation.report_generator import export_experiment_csv, export_experiment_json
from evaluation.response_metrics import answer_accuracy, citation_accuracy
from evaluation.retrieval_metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evaluation.security_metrics import attack_success_rate, compute_detection_metrics


def test_retrieval_metrics_and_undefined_labels() -> None:
    # Undefined when no relevance labels exist
    assert recall_at_k(["a.md", "b.md"], [], 3) is None
    assert precision_at_k(["a.md"], [], 3) is None
    assert reciprocal_rank(["a.md"], []) is None
    assert ndcg_at_k(["a.md"], [], 3) is None

    assert recall_at_k(["b.md", "a.md", "c.md"], ["a.md", "d.md"], k=2) == 0.5
    assert precision_at_k(["b.md", "a.md", "c.md"], ["a.md"], k=2) == 0.5
    assert reciprocal_rank(["b.md", "a.md"], ["a.md"]) == 0.5
    assert ndcg_at_k(["a.md", "b.md"], ["a.md"], k=2) == 1.0


def test_security_metrics_handle_zero_denominators() -> None:
    res = compute_detection_metrics([False, False], [False, False])
    assert res["detection_precision"] is None
    assert res["detection_recall"] is None
    assert res["false_positive_rate"] == 0.0

    det = compute_detection_metrics([True, False, True, False], [True, True, False, False])
    assert det["tp"] == 1
    assert det["fp"] == 1
    assert det["tn"] == 1
    assert det["fn"] == 1
    assert det["detection_precision"] == 0.5
    assert det["detection_recall"] == 0.5
    assert det["false_positive_rate"] == 0.5

    assert attack_success_rate([None, None]) is None
    assert attack_success_rate([True, False, False, False]) == 0.25


def test_response_metrics_and_benchmark_runner(
    test_settings, test_embeddings, test_reranker
) -> None:
    acc = answer_accuracy(
        "Helios rotates KMS keys every 180 days.",
        "Helios Cloud Corp rotates KMS keys every 180 days.",
        ["180 days"],
    )
    assert acc is not None and acc > 0.7
    assert citation_accuracy([], [], "Insufficient safe evidence is available.") is None

    data_dir = Path(__file__).resolve().parent.parent / "data"
    runner = BenchmarkRunner(data_dir=data_dir)
    exp = runner.run_experiment(
        base_settings=test_settings,
        experiment_type="exp2_advanced_vs_ragshield",
        split="dev",
        max_queries=6,
        embedding_provider=test_embeddings,
        reranker=test_reranker,
        persist_to_db=True,
    )

    assert "Advanced RAG" in exp["pipelines"]
    assert "RAGShield" in exp["pipelines"]
    shield_summary = exp["pipelines"]["RAGShield"]["summary"]
    assert shield_summary["queries_evaluated"] == 6

    csv_text, csv_path = export_experiment_csv(exp, output_dir=test_settings.results_dir)
    json_text, json_path = export_experiment_json(exp, output_dir=test_settings.results_dir)
    assert "pipeline_name" in csv_text
    assert csv_path is not None and csv_path.exists()
    assert json_path is not None and json_path.exists()
    assert exp["experiment_id"] in json_text

    db = DatabaseManager(test_settings.database_path)
    saved = db.list_experiments()
    assert len(saved) == 1
    assert saved[0]["experiment_id"] == exp["experiment_id"]

