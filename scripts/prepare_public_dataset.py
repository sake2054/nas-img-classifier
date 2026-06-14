from __future__ import annotations

import argparse
import logging
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils_io import (  # noqa: E402
    compute_sha256,
    ensure_dir,
    list_images,
    load_json,
    safe_open_image,
    unique_destination_path,
    write_csv,
)

LOGGER = logging.getLogger("prepare_public_dataset")
CLASS_NAMES = load_json(PROJECT_ROOT / "metadata" / "class_names.json")
OPENIMAGES_OBJECT_CLASSES = [
    "Book",
    "Bottle",
    "Camera",
    "Computer keyboard",
    "Laptop",
    "Mobile phone",
    "Mug",
    "Chair",
    "Toy",
    "Watch",
]


@dataclass(frozen=True)
class Candidate:
    filepath: Path
    target_label: str
    source_dataset: str
    source_original_label: str
    source_split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare public datasets in ImageFolder format.")
    parser.add_argument("--output_root", default="data_public", type=Path)
    parser.add_argument("--raw_root", default="raw_public", type=Path)
    parser.add_argument("--max_per_class_train", default=1500, type=int)
    parser.add_argument("--max_per_class_val", default=300, type=int)
    parser.add_argument("--max_per_class_test", default=300, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--download_food101", action="store_true")
    parser.add_argument("--download_rvlcdip", action="store_true")
    parser.add_argument("--download_places365", action="store_true")
    parser.add_argument("--download_openimages", action="store_true")
    parser.add_argument("--rico_raw_dir", type=Path, default=None)
    parser.add_argument("--raw_dir", action="append", type=Path, default=[], help="Manual raw dir with class-named folders.")
    parser.add_argument("--archive_path", action="append", type=Path, default=[], help="Archive to unpack under raw_root/_archives.")
    parser.add_argument("--openimages_min_relative_area", default=0.08, type=float)
    parser.add_argument("--disable_openimages_size_filter", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


def max_needed(args: argparse.Namespace) -> int:
    return args.max_per_class_train + args.max_per_class_val + args.max_per_class_test


def unpack_archives(raw_root: Path, archive_paths: Iterable[Path]) -> list[Path]:
    extracted_dirs: list[Path] = []
    archive_root = raw_root / "_archives"
    for archive_path in archive_paths:
        if not archive_path.exists():
            LOGGER.warning("Archive not found: %s", archive_path)
            continue
        destination = archive_root / sanitize_name(archive_path.stem)
        ensure_dir(destination)
        LOGGER.info("Unpacking %s into %s", archive_path, destination)
        try:
            shutil.unpack_archive(str(archive_path), str(destination))
            extracted_dirs.append(destination)
        except (shutil.ReadError, ValueError) as exc:
            LOGGER.error("Could not unpack %s: %s", archive_path, exc)
    return extracted_dirs


def infer_target_label(path: Path, search_root: Path) -> str | None:
    try:
        relative_parts = path.relative_to(search_root).parts
    except ValueError:
        relative_parts = path.parts
    for part in relative_parts[:-1]:
        if part in CLASS_NAMES:
            return part
    return None


def collect_manual_raw(raw_dirs: Iterable[Path]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for raw_dir in raw_dirs:
        if not raw_dir.exists():
            LOGGER.warning("Manual raw dir not found: %s", raw_dir)
            continue
        for image_path in list_images(raw_dir, recursive=True):
            target_label = infer_target_label(image_path, raw_dir)
            if target_label is None:
                continue
            candidates.append(
                Candidate(
                    filepath=image_path,
                    target_label=target_label,
                    source_dataset="manual_raw",
                    source_original_label=image_path.parent.name,
                    source_split="manual",
                )
            )
    return candidates


def collect_rico(rico_raw_dir: Path | None) -> list[Candidate]:
    if rico_raw_dir is None:
        return []
    if not rico_raw_dir.exists():
        LOGGER.warning("RICO raw directory not found: %s", rico_raw_dir)
        return []
    return [
        Candidate(
            filepath=image_path,
            target_label="screenshot",
            source_dataset="RICO",
            source_original_label="screenshot",
            source_split="manual_raw",
        )
        for image_path in list_images(rico_raw_dir, recursive=True)
    ]


def dataset_item_path(dataset, index: int) -> Path | None:
    for attr in ("_image_files", "imgs", "samples"):
        value = getattr(dataset, attr, None)
        if value is None:
            continue
        item = value[index]
        if isinstance(item, (tuple, list)):
            item = item[0]
        path = Path(item)
        return path if path.is_absolute() else Path(getattr(dataset, "root", ".")) / path
    return None


def dataset_item_label(dataset, index: int) -> str:
    try:
        _, label_index = dataset[index]
        classes = getattr(dataset, "classes", [])
        if isinstance(label_index, int) and 0 <= label_index < len(classes):
            return str(classes[label_index])
        return str(label_index)
    except Exception:
        return "unknown"


def export_dataset_image(dataset, index: int, destination: Path) -> Path | None:
    try:
        image, _ = dataset[index]
        ensure_dir(destination.parent)
        image.convert("RGB").save(destination)
        return destination
    except Exception as exc:
        LOGGER.debug("Could not export dataset item %s: %s", index, exc)
        return None


def collect_food101(raw_root: Path, needed: int, seed: int, download: bool) -> list[Candidate]:
    if not download:
        return []
    try:
        from torchvision.datasets import Food101
    except Exception as exc:
        LOGGER.error("torchvision Food101 is unavailable: %s", exc)
        return []

    candidates: list[Candidate] = []
    cache_dir = raw_root / "_project_cache" / "food101"
    rng = random.Random(seed)
    for split in ("train", "test"):
        if len(candidates) >= needed:
            break
        try:
            dataset = Food101(root=str(raw_root), split=split, download=True)
        except Exception as exc:
            LOGGER.error("Food101 download/load failed. Manual download may be required: %s", exc)
            break
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        for index in indices:
            if len(candidates) >= needed:
                break
            source_path = dataset_item_path(dataset, index)
            if source_path is None or not source_path.exists():
                source_path = export_dataset_image(dataset, index, cache_dir / split / f"food101_{index:07d}.jpg")
            if source_path is None:
                continue
            candidates.append(
                Candidate(
                    filepath=source_path,
                    target_label="food",
                    source_dataset="Food101",
                    source_original_label=dataset_item_label(dataset, index),
                    source_split=split,
                )
            )
    return candidates


def collect_rvlcdip(raw_root: Path, needed: int, download: bool) -> list[Candidate]:
    if not download:
        return []
    try:
        from datasets import load_dataset
    except Exception as exc:
        LOGGER.error("datasets.load_dataset is unavailable: %s", exc)
        return []

    candidates: list[Candidate] = []
    cache_dir = raw_root / "_project_cache" / "rvl_cdip"
    splits = ("train", "validation", "test")
    for split in splits:
        if len(candidates) >= needed:
            break
        try:
            dataset = load_dataset("aharley/rvl_cdip", split=split, streaming=True)
        except Exception as exc:
            LOGGER.error("RVL-CDIP load failed for split %s. Manual download may be required: %s", split, exc)
            continue
        for index, sample in enumerate(dataset):
            if len(candidates) >= needed:
                break
            image = sample.get("image")
            label = str(sample.get("label", "document"))
            destination = cache_dir / split / f"rvl_cdip_{index:08d}.jpg"
            try:
                ensure_dir(destination.parent)
                if hasattr(image, "convert"):
                    image.convert("RGB").save(destination)
                elif isinstance(image, (str, Path)) and Path(image).exists():
                    destination = Path(image)
                else:
                    continue
            except Exception as exc:
                LOGGER.debug("Skipping RVL-CDIP item %s/%s: %s", split, index, exc)
                continue
            candidates.append(
                Candidate(
                    filepath=destination,
                    target_label="document",
                    source_dataset="RVL-CDIP",
                    source_original_label=label,
                    source_split=split,
                )
            )
    return candidates


def collect_places365(raw_root: Path, needed: int, seed: int, download: bool) -> list[Candidate]:
    if not download:
        return []
    try:
        from torchvision.datasets import Places365
    except Exception as exc:
        LOGGER.error("torchvision Places365 is unavailable: %s", exc)
        return []

    candidates: list[Candidate] = []
    rng = random.Random(seed)
    for split in ("val", "train-standard"):
        if len(candidates) >= needed:
            break
        try:
            dataset = Places365(root=str(raw_root), split=split, small=True, download=True)
        except Exception as exc:
            LOGGER.error(
                "Places365 load failed for split %s. This dataset often requires manual download: %s",
                split,
                exc,
            )
            continue
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        for index in indices:
            if len(candidates) >= needed:
                break
            source_path = dataset_item_path(dataset, index)
            if source_path is None or not source_path.exists():
                continue
            candidates.append(
                Candidate(
                    filepath=source_path,
                    target_label="place",
                    source_dataset="Places365",
                    source_original_label=dataset_item_label(dataset, index),
                    source_split=split,
                )
            )
    return candidates


def detection_passes_area_filter(sample, min_relative_area: float, disabled: bool) -> tuple[bool, str]:
    if disabled:
        return True, "size_filter_disabled"
    try:
        detections = sample["ground_truth"].detections
    except Exception:
        return True, "no_detection_metadata"

    best_label = "unknown"
    for detection in detections:
        label = getattr(detection, "label", "unknown")
        bbox = getattr(detection, "bounding_box", None)
        if bbox is None or len(bbox) != 4:
            continue
        area = float(bbox[2]) * float(bbox[3])
        if area >= min_relative_area:
            return True, str(label)
        best_label = str(label)
    return False, best_label


def collect_openimages(
    target_label: str,
    needed: int,
    seed: int,
    download: bool,
    min_relative_area: float,
    disable_size_filter: bool,
) -> list[Candidate]:
    if not download:
        return []
    try:
        import fiftyone.zoo as foz
    except Exception as exc:
        LOGGER.error("fiftyone.zoo is unavailable: %s", exc)
        return []

    class_filter = ["Person"] if target_label == "people" else OPENIMAGES_OBJECT_CLASSES
    candidates: list[Candidate] = []
    for split in ("train", "validation", "test"):
        if len(candidates) >= needed:
            break
        remaining = needed - len(candidates)
        try:
            dataset = foz.load_zoo_dataset(
                "open-images-v7",
                split=split,
                label_types=["detections"],
                classes=class_filter,
                max_samples=remaining,
                shuffle=True,
                seed=seed,
            )
        except Exception as exc:
            LOGGER.error("Open Images load failed for %s/%s: %s", target_label, split, exc)
            continue
        for sample in dataset:
            if len(candidates) >= needed:
                break
            keep, source_label = detection_passes_area_filter(
                sample,
                min_relative_area=min_relative_area,
                disabled=disable_size_filter,
            )
            if not keep:
                continue
            candidates.append(
                Candidate(
                    filepath=Path(sample.filepath),
                    target_label=target_label,
                    source_dataset="OpenImagesV7",
                    source_original_label=source_label,
                    source_split=split,
                )
            )
    return candidates


def collect_candidates(args: argparse.Namespace) -> list[Candidate]:
    needed = max_needed(args)
    raw_dirs = [args.raw_root, *args.raw_dir]
    raw_dirs.extend(unpack_archives(args.raw_root, args.archive_path))

    candidates: list[Candidate] = []
    candidates.extend(collect_manual_raw(raw_dirs))
    candidates.extend(collect_rico(args.rico_raw_dir))
    candidates.extend(collect_food101(args.raw_root, needed, args.seed, args.download_food101))
    candidates.extend(collect_rvlcdip(args.raw_root, needed, args.download_rvlcdip))
    candidates.extend(collect_places365(args.raw_root, needed, args.seed, args.download_places365))
    candidates.extend(
        collect_openimages(
            "people",
            needed,
            args.seed,
            args.download_openimages,
            args.openimages_min_relative_area,
            args.disable_openimages_size_filter,
        )
    )
    candidates.extend(
        collect_openimages(
            "object",
            needed,
            args.seed + 1,
            args.download_openimages,
            args.openimages_min_relative_area,
            args.disable_openimages_size_filter,
        )
    )
    return candidates


def prepare_output_dirs(output_root: Path) -> None:
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            ensure_dir(output_root / split / class_name)


def deduplicate_and_split(candidates: list[Candidate], args: argparse.Namespace) -> list[dict[str, str]]:
    rng = random.Random(args.seed)
    seen_hashes: set[str] = set()
    grouped: dict[str, list[tuple[Candidate, str]]] = defaultdict(list)
    corrupt_count = 0
    duplicate_count = 0

    for candidate in candidates:
        if candidate.target_label not in CLASS_NAMES:
            continue
        if safe_open_image(candidate.filepath) is None:
            corrupt_count += 1
            continue
        try:
            file_hash = compute_sha256(candidate.filepath)
        except OSError as exc:
            LOGGER.debug("Could not hash %s: %s", candidate.filepath, exc)
            continue
        if file_hash in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(file_hash)
        grouped[candidate.target_label].append((candidate, file_hash))

    LOGGER.info("Skipped %s corrupt images and %s duplicate images.", corrupt_count, duplicate_count)

    manifest: list[dict[str, str]] = []
    split_limits = {
        "train": args.max_per_class_train,
        "val": args.max_per_class_val,
        "test": args.max_per_class_test,
    }
    split_order = ("train", "val", "test")

    for class_name in CLASS_NAMES:
        items = grouped[class_name]
        rng.shuffle(items)
        start = 0
        for split in split_order:
            limit = split_limits[split]
            selected = items[start : start + limit]
            start += limit
            if len(selected) < limit:
                LOGGER.warning(
                    "%s/%s has %s images, below requested %s.",
                    split,
                    class_name,
                    len(selected),
                    limit,
                )
            for index, (candidate, _file_hash) in enumerate(selected):
                filename = f"{sanitize_name(candidate.source_dataset)}_{index:06d}_{sanitize_name(candidate.filepath.name)}"
                destination = args.output_root / split / class_name / filename
                if not args.dry_run:
                    destination = unique_destination_path(destination)
                    ensure_dir(destination.parent)
                    shutil.copy2(candidate.filepath, destination)
                manifest.append(
                    {
                        "filepath": str(destination),
                        "target_label": class_name,
                        "source_dataset": candidate.source_dataset,
                        "source_original_label": candidate.source_original_label,
                        "source_split": candidate.source_split,
                        "project_split": split,
                    }
                )
    return manifest


def write_counts(manifest: list[dict[str, str]], output_path: Path) -> None:
    counter = Counter((row["project_split"], row["target_label"]) for row in manifest)
    rows = []
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            rows.append(
                {
                    "project_split": split,
                    "target_label": class_name,
                    "count": counter.get((split, class_name), 0),
                }
            )
    write_csv(rows, output_path, fieldnames=["project_split", "target_label", "count"])


def print_manual_dataset_notes(args: argparse.Namespace) -> None:
    if not args.download_food101:
        LOGGER.info("Food101 was not downloaded. Add --download_food101 or place food images under raw_public/food/.")
    if not args.download_rvlcdip:
        LOGGER.info("RVL-CDIP was not downloaded. Add --download_rvlcdip or place document images under raw_public/document/.")
    if not args.download_places365:
        LOGGER.info("Places365 was not downloaded. Add --download_places365 or place place images under raw_public/place/.")
    if not args.download_openimages:
        LOGGER.info("Open Images was not downloaded. Add --download_openimages or place people/object images under raw_public/people and raw_public/object.")
    if args.rico_raw_dir is None:
        LOGGER.info("RICO was not scanned. Add --rico_raw_dir PATH or place screenshots under raw_public/screenshot/.")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    random.seed(args.seed)
    prepare_output_dirs(args.output_root)
    print_manual_dataset_notes(args)

    candidates = collect_candidates(args)
    LOGGER.info("Collected %s candidate images before validation/deduplication.", len(candidates))
    manifest = deduplicate_and_split(candidates, args)
    LOGGER.info("Prepared %s manifest rows.", len(manifest))

    if args.dry_run:
        counts = Counter((row["project_split"], row["target_label"]) for row in manifest)
        for split in ("train", "val", "test"):
            LOGGER.info("%s counts: %s", split, {label: counts.get((split, label), 0) for label in CLASS_NAMES})
        LOGGER.info("Dry run enabled; no images or metadata files were written.")
        return 0

    metadata_dir = PROJECT_ROOT / "metadata"
    ensure_dir(metadata_dir)
    write_csv(
        manifest,
        metadata_dir / "public_manifest.csv",
        fieldnames=[
            "filepath",
            "target_label",
            "source_dataset",
            "source_original_label",
            "source_split",
            "project_split",
        ],
    )
    write_counts(manifest, metadata_dir / "public_counts.csv")
    LOGGER.info("Saved metadata/public_manifest.csv and metadata/public_counts.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
