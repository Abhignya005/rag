"""CSV and JSON export utilities for RAGShield experimental evaluation reports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any


def build_summary_rows(experiment: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten an experiment record into tabular summary rows (one per pipeline)."""
    rows: list[dict[str, Any]] = []
    pipelines = experiment.get("pipelines", {})
    for pipeline_name, payload in pipelines.items():
        summary = dict(payload.get("summary", {}))
        row = {
            "experiment_id": experiment.get("experiment_id", ""),
            "experiment_name": experiment.get("experiment_name", ""),
            "dataset_version": experiment.get("dataset_version", ""),
            "model_name": experiment.get("model_name", ""),
            "is_mock": experiment.get("is_mock", False),
            "executed_at": experiment.get("executed_at", ""),
            "pipeline_name": pipeline_name,
        }
        row.update(summary)
        rows.append(row)
    return rows


def export_experiment_json(experiment: dict[str, Any], output_dir: Path | None = None) -> tuple[str, Path | None]:
    """Serialize experiment report to JSON string and optionally save to disk."""
    content = json.dumps(experiment, indent=2)
    saved_path: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        exp_id = experiment.get("experiment_id", "experiment")
        saved_path = output_dir / f"{exp_id}.json"
        saved_path.write_text(content, encoding="utf-8")
    return content, saved_path


def export_experiment_csv(experiment: dict[str, Any], output_dir: Path | None = None) -> tuple[str, Path | None]:
    """Serialize experiment summary table to CSV string and optionally save to disk."""
    rows = build_summary_rows(experiment)
    buffer = io.StringIO()
    if rows:
        fieldnames = list(rows[0].keys())
        for r in rows[1:]:
            for key in r.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    csv_text = buffer.getvalue()
    saved_path: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        exp_id = experiment.get("experiment_id", "experiment")
        saved_path = output_dir / f"{exp_id}.csv"
        saved_path.write_text(csv_text, encoding="utf-8")
    return csv_text, saved_path

