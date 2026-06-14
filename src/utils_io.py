from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}


def set_seed(seed: int) -> None:
    """Set common random seeds for reproducible project-level splits/training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def list_images(root: str | Path, recursive: bool = True) -> list[Path]:
    """Return image paths sorted for deterministic processing."""
    root_path = Path(root)
    if not root_path.exists():
        return []

    iterator = root_path.rglob("*") if recursive else root_path.iterdir()
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _open_image_with_pillow(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            img.load()
            return img
    except (UnidentifiedImageError, OSError, ValueError):
        raise


def safe_open_image(path: str | Path) -> Image.Image | None:
    """Open an image as RGB, honoring EXIF orientation; return None if corrupt."""
    path_obj = Path(path)
    try:
        return _open_image_with_pillow(path_obj)
    except (UnidentifiedImageError, OSError, ValueError):
        if path_obj.suffix.lower() not in {".heic", ".heif"}:
            return None

    try:
        with tempfile.TemporaryDirectory(prefix="nas_img_heic_") as temp_dir:
            converted_path = Path(temp_dir) / f"{path_obj.stem}.jpg"
            try:
                subprocess.run(
                    ["heif-convert", str(path_obj), str(converted_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (FileNotFoundError, subprocess.CalledProcessError):
                subprocess.run(
                    ["sips", "-s", "format", "jpeg", str(path_obj), "--out", str(converted_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            return _open_image_with_pillow(converted_path)
    except (FileNotFoundError, subprocess.CalledProcessError, UnidentifiedImageError, OSError, ValueError):
        return None


def compute_sha256(path: str | Path) -> str:
    """Compute a SHA-256 digest without loading the full file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def unique_destination_path(dest_path: str | Path) -> Path:
    """Return a non-existing path by appending _001, _002, ... if needed."""
    dest = Path(dest_path)
    if not dest.exists():
        return dest

    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    index = 1
    while True:
        candidate = parent / f"{stem}_{index:03d}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    path_obj.write_text(json.dumps(data, indent=indent, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _infer_fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def write_csv(
    rows: Iterable[Mapping[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
) -> None:
    """Write dictionaries to CSV with stable columns and parent creation."""
    row_list = list(rows)
    if fieldnames is None:
        fieldnames = _infer_fieldnames(row_list)

    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    with path_obj.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in row_list:
            writer.writerow(row)
