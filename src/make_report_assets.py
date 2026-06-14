from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dataset_utils import load_class_names
from utils_io import ensure_dir, list_images, write_csv

LOGGER = logging.getLogger("make_report_assets")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create slide-ready CSV and PNG assets from results.")
    parser.add_argument("--results_dir", default="results", type=Path)
    parser.add_argument("--report_assets_dir", default="report_assets", type=Path)
    parser.add_argument("--metadata_dir", default="metadata", type=Path)
    parser.add_argument("--data_root", default="data_public", type=Path)
    return parser.parse_args()


def latest_metrics(results_dir: Path) -> pd.DataFrame:
    metrics_path = results_dir / "metrics_summary_append.csv"
    if not metrics_path.exists():
        LOGGER.warning("Missing %s. Run evaluation scripts first.", metrics_path)
        return pd.DataFrame()
    df = pd.read_csv(metrics_path)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")
    subset = [column for column in ["model_name", "model_type", "dataset_name"] if column in df.columns]
    if subset:
        df = df.drop_duplicates(subset=subset, keep="last")
    return df


def dataset_group(name: str) -> str:
    lower = str(name).lower()
    if "public" in lower:
        return "public"
    if "private" in lower:
        return "private"
    return str(name)


def save_metric_plot(df: pd.DataFrame, metric: str, output_path: Path, title: str) -> None:
    ensure_dir(output_path.parent)
    if df.empty or metric not in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, "No metrics available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        return

    plot_df = df.copy()
    plot_df["dataset_group"] = plot_df["dataset_name"].map(dataset_group)
    plot_df["model_label"] = plot_df["model_name"].astype(str)
    pivot = plot_df.pivot_table(index="model_label", columns="dataset_group", values=metric, aggfunc="mean")
    pivot = pivot.reindex(columns=[column for column in ["public", "private"] if column in pivot.columns] + [column for column in pivot.columns if column not in {"public", "private"}])

    fig, ax = plt.subplots(figsize=(9, 4.8))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="dataset")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_speed_size_table(df: pd.DataFrame, output_path: Path) -> None:
    if df.empty:
        write_csv([], output_path, fieldnames=["model_name", "model_type", "avg_ms_per_image", "model_size_mb"])
        return
    table = (
        df.groupby(["model_name", "model_type"], dropna=False)
        .agg(avg_ms_per_image=("avg_ms_per_image", "mean"), model_size_mb=("model_size_mb", "first"))
        .reset_index()
    )
    ensure_dir(output_path.parent)
    table.to_csv(output_path, index=False)


def load_or_scan_counts(metadata_dir: Path, data_root: Path) -> pd.DataFrame:
    counts_path = metadata_dir / "public_counts.csv"
    if counts_path.exists():
        return pd.read_csv(counts_path)

    class_names = load_class_names()
    rows = []
    for split in ("train", "val", "test"):
        for class_name in class_names:
            count = len(list_images(data_root / split / class_name, recursive=True))
            rows.append({"project_split": split, "target_label": class_name, "count": count})
    return pd.DataFrame(rows)


def save_counts_plot(counts_df: pd.DataFrame, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    if counts_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, "No data counts available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        return

    pivot = counts_df.pivot_table(index="project_split", columns="target_label", values="count", aggfunc="sum").fillna(0)
    pivot = pivot.reindex(index=[split for split in ["train", "val", "test"] if split in pivot.index])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Image count")
    ax.set_xlabel("")
    ax.set_title("Public data counts by split")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="class", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    ensure_dir(args.results_dir)
    ensure_dir(args.report_assets_dir)

    metrics_df = latest_metrics(args.results_dir)
    comparison_path = args.results_dir / "model_comparison_summary.csv"
    if metrics_df.empty:
        write_csv(
            [],
            comparison_path,
            fieldnames=[
                "model_name",
                "model_type",
                "dataset_name",
                "accuracy",
                "macro_f1",
                "weighted_f1",
                "avg_ms_per_image",
                "model_size_mb",
            ],
        )
    else:
        metrics_df.to_csv(comparison_path, index=False)
    LOGGER.info("Saved %s", comparison_path)

    save_metric_plot(
        metrics_df,
        "accuracy",
        args.report_assets_dir / "model_accuracy_public_vs_private.png",
        "Model accuracy: public vs private",
    )
    save_metric_plot(
        metrics_df,
        "macro_f1",
        args.report_assets_dir / "model_macro_f1_public_vs_private.png",
        "Model macro F1: public vs private",
    )
    save_speed_size_table(metrics_df, args.report_assets_dir / "model_speed_size_table.csv")

    counts_df = load_or_scan_counts(args.metadata_dir, args.data_root)
    counts_df.to_csv(args.results_dir / "data_counts_by_split.csv", index=False)
    save_counts_plot(counts_df, args.report_assets_dir / "data_counts_by_split.png")
    LOGGER.info("Report assets saved under %s", args.report_assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
