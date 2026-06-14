from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils_io import compute_sha256, ensure_dir, list_images, load_json, safe_open_image, write_csv  # noqa: E402

LOGGER = logging.getLogger("check_dataset")
CLASS_NAMES = load_json(PROJECT_ROOT / "metadata" / "class_names.json")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ImageFolder dataset structure and leakage.")
    parser.add_argument("--data_root", default="data_public", type=Path)
    parser.add_argument("--min_images_per_class", default=1, type=int)
    parser.add_argument("--results_dir", default="results", type=Path)
    return parser.parse_args()


def add_row(rows: list[dict[str, str]], check: str, status: str, split: str = "", target_label: str = "", value: int | str = "", detail: str = "") -> None:
    rows.append(
        {
            "check": check,
            "status": status,
            "split": split,
            "target_label": target_label,
            "value": value,
            "detail": detail,
        }
    )


def validate_structure(data_root: Path, min_images: int, rows: list[dict[str, str]]) -> dict[tuple[str, str], list[Path]]:
    split_class_images: dict[tuple[str, str], list[Path]] = {}
    for split in SPLITS:
        for class_name in CLASS_NAMES:
            class_dir = data_root / split / class_name
            if not class_dir.exists():
                add_row(rows, "class_folder_exists", "FAIL", split, class_name, 0, f"Missing {class_dir}")
                split_class_images[(split, class_name)] = []
                continue
            add_row(rows, "class_folder_exists", "PASS", split, class_name, 1, str(class_dir))
            images = list_images(class_dir, recursive=True)
            split_class_images[(split, class_name)] = images
            status = "PASS" if len(images) >= min_images else "FAIL"
            add_row(rows, "min_images_per_class", status, split, class_name, len(images), f"Required >= {min_images}")
    return split_class_images


def validate_corruption_and_hashes(
    split_class_images: dict[tuple[str, str], list[Path]],
    rows: list[dict[str, str]],
) -> None:
    hash_to_records: dict[str, list[tuple[str, str, Path]]] = defaultdict(list)
    for (split, class_name), image_paths in split_class_images.items():
        corrupted = 0
        for image_path in image_paths:
            if safe_open_image(image_path) is None:
                corrupted += 1
                continue
            try:
                file_hash = compute_sha256(image_path)
            except OSError as exc:
                corrupted += 1
                LOGGER.debug("Could not hash %s: %s", image_path, exc)
                continue
            hash_to_records[file_hash].append((split, class_name, image_path))
        status = "PASS" if corrupted == 0 else "FAIL"
        add_row(rows, "corrupted_images", status, split, class_name, corrupted)

    leakage_count = 0
    for file_hash, records in hash_to_records.items():
        splits = {record[0] for record in records}
        if len(splits) <= 1:
            continue
        leakage_count += 1
        detail = " | ".join(f"{split}/{label}:{path}" for split, label, path in records)
        add_row(rows, "duplicate_hash_across_splits", "FAIL", value=file_hash, detail=detail)

    if leakage_count == 0:
        add_row(rows, "duplicate_hash_across_splits", "PASS", value=0, detail="No identical hashes across train/val/test.")
    else:
        LOGGER.warning("Found %s duplicate hashes crossing project splits.", leakage_count)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    rows: list[dict[str, str]] = []
    split_class_images = validate_structure(args.data_root, args.min_images_per_class, rows)
    validate_corruption_and_hashes(split_class_images, rows)

    output_path = ensure_dir(args.results_dir) / "check_dataset_report.csv"
    write_csv(
        rows,
        output_path,
        fieldnames=["check", "status", "split", "target_label", "value", "detail"],
    )
    failures = sum(1 for row in rows if row["status"] == "FAIL")
    LOGGER.info("Saved %s with %s failure rows.", output_path, failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
