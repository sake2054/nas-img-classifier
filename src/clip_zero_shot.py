from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable, Sequence

import torch
from tqdm import tqdm

from dataset_utils import ProjectImageFolder, load_class_names
from eval_utils import probabilities_to_json, save_evaluation_outputs
from utils_io import safe_open_image

LOGGER = logging.getLogger("clip_zero_shot")

PROMPTS = {
    "screenshot": "a screenshot of a phone or computer screen",
    "document": "a photo of a document, paper, receipt, note, or printed material",
    "food": "a photo of food, meal, dessert, or drink",
    "people": "a photo of a person or people",
    "place": "a photo of a place, building, street, landscape, or scenery",
    "object": "a photo of an object, product, device, book, or equipment",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CLIP zero-shot classification.")
    parser.add_argument("--data_dir", default="data_public/test", type=Path)
    parser.add_argument("--dataset_name", default="public_test")
    parser.add_argument("--checkpoint", default="openai/clip-vit-base-patch32")
    parser.add_argument("--threshold", default=0.60, type=float)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results_dir", default="results", type=Path)
    parser.add_argument("--report_assets_dir", default="report_assets", type=Path)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batched(items: Sequence[tuple[str, int]], batch_size: int) -> Iterable[Sequence[tuple[str, int]]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    device = resolve_device(args.device)
    class_names = load_class_names()
    prompts = [PROMPTS[class_name] for class_name in class_names]

    try:
        from transformers import CLIPModel, CLIPProcessor
    except Exception as exc:
        raise RuntimeError("transformers is required for CLIP zero-shot evaluation.") from exc

    LOGGER.info("Loading CLIP checkpoint: %s", args.checkpoint)
    processor = CLIPProcessor.from_pretrained(args.checkpoint)
    model = CLIPModel.from_pretrained(args.checkpoint).to(device)
    model.eval()

    dataset = ProjectImageFolder(
        args.data_dir,
        class_names=class_names,
        extra_classes=["other"],
        ignore_classes=["_unlabeled"],
    )
    LOGGER.info("Evaluating CLIP zero-shot on %s (%s images).", args.data_dir, len(dataset))

    prediction_rows: list[dict] = []
    start_time = time.time()
    with torch.inference_mode():
        for batch_samples in tqdm(list(batched(dataset.samples, args.batch_size)), desc="clip"):
            images = []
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
                images.append(image)
                metadata.append((filepath, true_label))
            if not images:
                continue

            inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            logits = model(**inputs).logits_per_image
            probs = torch.softmax(logits, dim=1).detach().cpu()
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
        model_name=args.checkpoint,
        dataset_name=args.dataset_name,
        threshold=args.threshold,
        results_dir=args.results_dir,
        report_assets_dir=args.report_assets_dir,
        model_type="clip_zero_shot",
        elapsed_seconds=time.time() - start_time,
    )
    LOGGER.info(
        "Saved CLIP outputs. accuracy=%.4f macro_f1=%.4f other_rejection_rate=%.4f",
        summary["accuracy"],
        summary["macro_f1"],
        summary["other_rejection_rate"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
