from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from utils_io import list_images  # noqa: E402

LOGGER = logging.getLogger("run_pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convenience pipeline runner for the scaffold.")
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--models", nargs="+", default=["efficientnet_b0", "resnet18", "mobilenet_v3_large"])
    parser.add_argument("--threshold", default=0.60, type=float)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data_root", default="data_public", type=Path)
    parser.add_argument("--private_test_dir", default="data_private/test", type=Path)
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    LOGGER.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def has_images(path: Path) -> bool:
    return bool(list_images(path, recursive=True)) if path.exists() else False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    python = sys.executable

    if ".venv" not in python:
        LOGGER.warning("This pipeline is intended to be run with .venv/bin/python. Current interpreter: %s", python)

    if not args.skip_prepare:
        run_command([python, "scripts/prepare_public_dataset.py", "--output_root", str(args.data_root)])

    run_command([python, "scripts/check_dataset.py", "--data_root", str(args.data_root)])

    if not args.skip_train:
        for model_name in args.models:
            run_command(
                [
                    python,
                    "src/train.py",
                    "--model_name",
                    model_name,
                    "--data_root",
                    str(args.data_root),
                    "--epochs",
                    str(args.epochs),
                    "--batch_size",
                    str(args.batch_size),
                    "--num_workers",
                    str(args.num_workers),
                    "--device",
                    args.device,
                ]
            )

    if not args.skip_eval:
        public_test_dir = args.data_root / "test"
        for model_name in args.models:
            checkpoint = Path("models") / f"{model_name}_best.pt"
            if not checkpoint.exists():
                LOGGER.warning("Skipping supervised eval for %s; checkpoint missing: %s", model_name, checkpoint)
                continue
            if has_images(public_test_dir):
                run_command(
                    [
                        python,
                        "src/evaluate.py",
                        "--model_path",
                        str(checkpoint),
                        "--data_dir",
                        str(public_test_dir),
                        "--dataset_name",
                        "public_test",
                        "--threshold",
                        str(args.threshold),
                        "--device",
                        args.device,
                    ]
                )
            if has_images(args.private_test_dir):
                run_command(
                    [
                        python,
                        "src/evaluate.py",
                        "--model_path",
                        str(checkpoint),
                        "--data_dir",
                        str(args.private_test_dir),
                        "--dataset_name",
                        "private_test",
                        "--threshold",
                        str(args.threshold),
                        "--device",
                        args.device,
                    ]
                )

        if has_images(public_test_dir):
            run_command(
                [
                    python,
                    "src/clip_zero_shot.py",
                    "--data_dir",
                    str(public_test_dir),
                    "--dataset_name",
                    "public_test",
                    "--threshold",
                    str(args.threshold),
                    "--device",
                    args.device,
                ]
            )
        if has_images(args.private_test_dir):
            run_command(
                [
                    python,
                    "src/clip_zero_shot.py",
                    "--data_dir",
                    str(args.private_test_dir),
                    "--dataset_name",
                    "private_test",
                    "--threshold",
                    str(args.threshold),
                    "--device",
                    args.device,
                ]
            )

    run_command([python, "src/make_report_assets.py", "--data_root", str(args.data_root)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
