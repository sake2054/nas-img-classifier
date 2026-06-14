from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from utils_io import ensure_dir, write_csv


def safe_name(name: str) -> str:
    return name.replace("/", "-").replace(" ", "_")


def probabilities_to_json(probabilities: Sequence[float], class_names: Sequence[str]) -> str:
    values = {label: float(probabilities[index]) for index, label in enumerate(class_names)}
    return json.dumps(values, ensure_ascii=False)


def append_csv_row(path: str | Path, row: Mapping[str, Any], fieldnames: Sequence[str]) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    exists = path_obj.exists()
    with path_obj.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _save_classification_report(
    y_true: list[str],
    y_pred: list[str],
    class_names: Sequence[str],
    output_path: Path,
) -> dict[str, Any]:
    if not y_true:
        write_csv([], output_path, fieldnames=["label", "precision", "recall", "f1-score", "support"])
        return {}

    report = classification_report(
        y_true,
        y_pred,
        labels=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            row = {"label": label}
            row.update(metrics)
            rows.append(row)
        else:
            rows.append({"label": label, "precision": metrics})
    write_csv(rows, output_path)
    return report


def _plot_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    class_names: Sequence[str],
    output_path: Path,
    title: str,
) -> None:
    ensure_dir(output_path.parent)
    matrix = confusion_matrix(y_true, y_pred, labels=list(class_names)) if y_true else np.zeros((len(class_names), len(class_names)))
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), labels=class_names)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(int(matrix[row, col])), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_per_class_f1(
    report: Mapping[str, Any],
    class_names: Sequence[str],
    output_path: Path,
    title: str,
) -> None:
    ensure_dir(output_path.parent)
    scores = [float(report.get(label, {}).get("f1-score", 0.0)) for label in class_names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(class_names, scores, color="#4C78A8")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_evaluation_outputs(
    prediction_rows: list[dict[str, Any]],
    class_names: Sequence[str],
    model_name: str,
    dataset_name: str,
    threshold: float,
    results_dir: str | Path,
    report_assets_dir: str | Path,
    model_type: str,
    elapsed_seconds: float,
    model_path: str | Path | None = None,
    model_size_mb: float | None = None,
) -> dict[str, Any]:
    """Save predictions, metrics, confusion matrix, F1 chart, and summary row."""
    model_key = safe_name(model_name)
    dataset_key = safe_name(dataset_name)
    results_path = ensure_dir(results_dir)
    assets_path = ensure_dir(report_assets_dir)

    predictions_path = results_path / f"predictions_{model_key}_{dataset_key}.csv"
    report_path = results_path / f"classification_report_{model_key}_{dataset_key}.csv"
    confusion_path = assets_path / f"confusion_matrix_{model_key}_{dataset_key}.png"
    f1_path = assets_path / f"per_class_f1_{model_key}_{dataset_key}.png"

    fieldnames = [
        "filepath",
        "true_label",
        "model_pred_label",
        "predicted_label",
        "confidence",
        "is_rejected",
        "all_probabilities",
        "status",
    ]
    write_csv(prediction_rows, predictions_path, fieldnames=fieldnames)

    known_rows = [
        row
        for row in prediction_rows
        if row.get("true_label") in class_names and row.get("model_pred_label") in class_names
    ]
    y_true = [str(row["true_label"]) for row in known_rows]
    y_pred = [str(row["model_pred_label"]) for row in known_rows]

    report = _save_classification_report(y_true, y_pred, class_names, report_path)
    _plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        confusion_path,
        title=f"{model_name} on {dataset_name}",
    )
    _plot_per_class_f1(
        report,
        class_names,
        f1_path,
        title=f"Per-class F1: {model_name} on {dataset_name}",
    )

    other_rows = [row for row in prediction_rows if row.get("true_label") == "other"]
    known_rejected = sum(1 for row in known_rows if str(row.get("is_rejected")) == "True")
    other_rejected = sum(1 for row in other_rows if str(row.get("is_rejected")) == "True")
    accuracy = accuracy_score(y_true, y_pred) if y_true else 0.0
    macro_f1 = f1_score(y_true, y_pred, labels=list(class_names), average="macro", zero_division=0) if y_true else 0.0
    weighted_f1 = f1_score(y_true, y_pred, labels=list(class_names), average="weighted", zero_division=0) if y_true else 0.0
    avg_ms = (elapsed_seconds / max(len(prediction_rows), 1)) * 1000.0

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "model_type": model_type,
        "dataset_name": dataset_name,
        "threshold": threshold,
        "num_samples": len(prediction_rows),
        "num_known_samples": len(known_rows),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "known_rejected": known_rejected,
        "known_rejection_rate": known_rejected / max(len(known_rows), 1),
        "other_samples": len(other_rows),
        "other_rejected": other_rejected,
        "other_rejection_rate": other_rejected / max(len(other_rows), 1),
        "avg_ms_per_image": avg_ms,
        "model_path": str(model_path) if model_path else "",
        "model_size_mb": model_size_mb if model_size_mb is not None else "",
    }

    summary_fields = list(summary.keys())
    append_csv_row(results_path / "metrics_summary_append.csv", summary, summary_fields)
    return summary
