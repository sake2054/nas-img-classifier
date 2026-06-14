from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable, Sequence

import torch
from tqdm import tqdm

from dataset_utils import ProjectImageFolder
from eval_utils import probabilities_to_json, save_evaluation_outputs
from models import build_model, estimate_model_file_size
from transforms import get_eval_transforms
from utils_io import safe_open_image

LOGGER = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a supervised checkpoint.")
    parser.add_argument("--model_path", default="models/efficientnet_b0_best.pt", type=Path)
    parser.add_argument("--data_dir", default="data_public/test", type=Path)
    parser.add_argument("--dataset_name", default="public_test")
    parser.add_argument("--threshold", default=0.60, type=float)
    parser.add_argument("--results_dir", default="results", type=Path)
    parser.add_argument("--report_assets_dir", default="report_assets", type=Path)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def batched(items: Sequence[tuple[str, int]], batch_size: int) -> Iterable[Sequence[tuple[str, int]]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.model_path, device)
    model_name = checkpoint["model_name"]
    class_names = checkpoint["class_names"]

    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    transform = get_eval_transforms(model_name)
    dataset = ProjectImageFolder(
        args.data_dir,
        class_names=class_names,
        extra_classes=["other"],
        ignore_classes=["_unlabeled"],
    )
    LOGGER.info("Evaluating %s on %s (%s images).", model_name, args.data_dir, len(dataset))

    prediction_rows: list[dict] = []
    start_time = time.time()
    with torch.inference_mode():
        for batch_samples in tqdm(list(batched(dataset.samples, args.batch_size)), desc="evaluate"):
            tensors = []
            metadata = []
            for filepath, target_index in batch_samples:
                true_label = dataset.classes[target_index]
                image = safe_open_image(filepath)
                if image is None:
                    prediction_rows.append(
                        {
                            "filepath": filepath,
                            "true_label": true_label,
                            "model_pred_label": "",
                            "predicted_label": "corrupt",
                            "confidence": 0.0,
                            "is_rejected": True,
                            "all_probabilities": "{}",
                            "status": "corrupt",
                        }
                    )
                    continue
                tensors.append(transform(image))
                metadata.append((filepath, true_label))
            if not tensors:
                continue
            images = torch.stack(tensors).to(device)
            probs = torch.softmax(model(images), dim=1).detach().cpu()
            confidences, pred_indices = probs.max(dim=1)
            for row_index, (filepath, true_label) in enumerate(metadata):
                confidence = float(confidences[row_index].item())
                model_pred_label = class_names[int(pred_indices[row_index].item())]
                predicted_label = model_pred_label if confidence >= args.threshold else "other"
                prediction_rows.append(
                    {
                        "filepath": filepath,
                        "true_label": true_label,
                        "model_pred_label": model_pred_label,
                        "predicted_label": predicted_label,
                        "confidence": confidence,
                        "is_rejected": confidence < args.threshold,
                        "all_probabilities": probabilities_to_json(probs[row_index].tolist(), class_names),
                        "status": "ok",
                    }
                )

    summary = save_evaluation_outputs(
        prediction_rows=prediction_rows,
        class_names=class_names,
        model_name=model_name,
        dataset_name=args.dataset_name,
        threshold=args.threshold,
        results_dir=args.results_dir,
        report_assets_dir=args.report_assets_dir,
        model_type="supervised",
        elapsed_seconds=time.time() - start_time,
        model_path=args.model_path,
        model_size_mb=estimate_model_file_size(args.model_path),
    )
    LOGGER.info(
        "Saved evaluation outputs. accuracy=%.4f macro_f1=%.4f other_rejection_rate=%.4f",
        summary["accuracy"],
        summary["macro_f1"],
        summary["other_rejection_rate"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
