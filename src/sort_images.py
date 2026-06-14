from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

from models import build_model
from transforms import get_eval_transforms
from utils_io import ensure_dir, list_images, safe_open_image, unique_destination_path, write_csv

LOGGER = logging.getLogger("sort_images")

CLIP_PRIMARY_SUBJECT_PROMPTS = {
    "screenshot": "a direct digital screenshot of a phone or computer screen, not a camera photo",
    "document": "a document, ticket, receipt, printed paper, or note is the main subject",
    "food": "food, snack, dessert, drink, or a meal is the main subject",
    "people": "one or more people, faces, portraits, selfies, or a group photo are the main subject",
    "place": (
        "an outdoor place, venue, road, stadium, stage, landscape, building, street, "
        "vehicle ride view, or scenery is the main subject; people may be incidental"
    ),
    "object": "a hand holding an object, product, device, tool, souvenir, toy, steering wheel, or equipment is the main subject",
}

CLIP_ROAD_SCENE_PROMPTS = {
    "screenshot": "a direct digital screenshot of a phone or computer screen, not a camera photo",
    "document": "a document, ticket, receipt, printed paper, or note is the main subject",
    "food": "food, snack, dessert, drink, or a meal is the main subject",
    "people": "one or more people, faces, portraits, selfies, or a group photo are the main subject",
    "place": (
        "a road, street, track, driver point of view, vehicle ride view, venue, stadium, "
        "stage, landscape, building, outdoor place, or scenery is the main subject; "
        "people or hands may be incidental"
    ),
    "object": (
        "a handheld object, product, device, tool, souvenir, toy, or equipment is the main subject, "
        "not a road, venue, landscape, or scenery"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sort unlabeled inbox images with a trained classifier.")
    parser.add_argument("--model_path", default="models/efficientnet_b0_best.pt", type=Path)
    parser.add_argument("--input_dir", default="data_private/inbox", type=Path)
    parser.add_argument("--output_dir", default="sorted_output", type=Path)
    parser.add_argument("--threshold", default=0.60, type=float)
    parser.add_argument("--mode", choices=["copy", "move"], default="copy")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--refine_people_with_clip", action="store_true")
    parser.add_argument("--clip_checkpoint", default="openai/clip-vit-base-patch32")
    parser.add_argument("--clip_local_files_only", action="store_true")
    parser.add_argument("--people_clip_keep_threshold", default=0.35, type=float)
    parser.add_argument("--road_scene_place_threshold", default=0.85, type=float)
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


def reserved_unique_path(path: Path, reserved: set[Path]) -> Path:
    candidate = unique_destination_path(path)
    if candidate not in reserved:
        reserved.add(candidate)
        return candidate
    index = 1
    while True:
        next_candidate = candidate.with_name(f"{candidate.stem}_{index:03d}{candidate.suffix}")
        if not next_candidate.exists() and next_candidate not in reserved:
            reserved.add(next_candidate)
            return next_candidate
        index += 1


def load_clip_refiner(args: argparse.Namespace, device: torch.device, class_names: list[str]):
    if not args.refine_people_with_clip:
        return None
    try:
        from transformers import CLIPModel, CLIPProcessor
    except Exception as exc:
        raise RuntimeError("transformers is required for --refine_people_with_clip.") from exc

    clip_labels = [label for label in class_names if label in CLIP_PRIMARY_SUBJECT_PROMPTS]
    clip_prompts = [CLIP_PRIMARY_SUBJECT_PROMPTS[label] for label in clip_labels]
    road_scene_prompts = [CLIP_ROAD_SCENE_PROMPTS[label] for label in clip_labels]
    processor = CLIPProcessor.from_pretrained(
        args.clip_checkpoint,
        local_files_only=args.clip_local_files_only,
    )
    model = CLIPModel.from_pretrained(
        args.clip_checkpoint,
        local_files_only=args.clip_local_files_only,
    ).to(device)
    model.eval()
    return processor, model, clip_labels, clip_prompts, road_scene_prompts


def score_clip_labels(image, processor, model, labels: list[str], prompts: list[str], device: torch.device) -> dict[str, float]:
    inputs = processor(text=prompts, images=[image], return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    probs = torch.softmax(model(**inputs).logits_per_image, dim=1).detach().cpu()[0]
    return {label: float(probs[index].item()) for index, label in enumerate(labels)}


def refine_people_prediction(
    image,
    output_label: str,
    class_names: list[str],
    clip_refiner,
    device: torch.device,
    keep_threshold: float,
    road_scene_place_threshold: float,
) -> tuple[str, str, float | str, dict[str, float], str]:
    if output_label != "people" or clip_refiner is None:
        return output_label, "", "", {}, "supervised"

    processor, model, clip_labels, clip_prompts, road_scene_prompts = clip_refiner
    clip_values = score_clip_labels(image, processor, model, clip_labels, clip_prompts, device)
    clip_label = max(clip_values, key=clip_values.get)
    clip_confidence = clip_values[clip_label]
    people_score = clip_values.get("people", 0.0)

    if clip_label == "people" or people_score >= keep_threshold:
        return "people", clip_label, clip_confidence, clip_values, "clip_kept_people"
    if clip_label == "object":
        road_values = score_clip_labels(image, processor, model, clip_labels, road_scene_prompts, device)
        road_label = max(road_values, key=road_values.get)
        road_place_score = road_values.get("place", 0.0)
        if road_label == "place" and road_place_score >= road_scene_place_threshold:
            merged_values = {f"primary.{label}": value for label, value in clip_values.items()}
            merged_values.update({f"road_scene.{label}": value for label, value in road_values.items()})
            return "place", "place", road_place_score, merged_values, "clip_refined_people_road_scene"
    if clip_label in class_names:
        return clip_label, clip_label, clip_confidence, clip_values, "clip_refined_people"
    return output_label, clip_label, clip_confidence, clip_values, "clip_no_supported_refinement"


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
    clip_refiner = load_clip_refiner(args, device, class_names)

    image_paths = list_images(args.input_dir, recursive=args.recursive)
    if not image_paths:
        LOGGER.warning("No images found in %s", args.input_dir)

    rows: list[dict] = []
    reserved_paths: set[Path] = set()
    ensure_dir(args.output_dir)

    # Private images are processed locally only; this script does not upload them.
    with torch.inference_mode():
        for image_path in tqdm(image_paths, desc="sort"):
            timestamp = datetime.now().isoformat(timespec="seconds")
            image = safe_open_image(image_path)
            if image is None:
                rows.append(
                    {
                        "original_path": str(image_path),
                        "output_path": "",
                        "predicted_label": "corrupt",
                        "confidence": 0.0,
                        "all_probabilities": "{}",
                        "action": "skipped_corrupt",
                        "timestamp": timestamp,
                    }
                )
                continue

            tensor = transform(image).unsqueeze(0).to(device)
            probs = torch.softmax(model(tensor), dim=1).detach().cpu()[0]
            confidence, pred_index = probs.max(dim=0)
            confidence_value = float(confidence.item())
            model_label = class_names[int(pred_index.item())]
            output_label = model_label if confidence_value >= args.threshold else "other"
            output_label, clip_label, clip_confidence, clip_probabilities, decision_reason = refine_people_prediction(
                image=image,
                output_label=output_label,
                class_names=class_names,
                clip_refiner=clip_refiner,
                device=device,
                keep_threshold=args.people_clip_keep_threshold,
                road_scene_place_threshold=args.road_scene_place_threshold,
            )
            output_dir = ensure_dir(args.output_dir / output_label)
            output_path = reserved_unique_path(output_dir / image_path.name, reserved_paths)

            action = f"{args.mode}d"
            if args.dry_run:
                action = f"dry_run_{args.mode}"
            elif args.mode == "copy":
                shutil.copy2(image_path, output_path)
            else:
                shutil.move(str(image_path), str(output_path))

            rows.append(
                {
                    "original_path": str(image_path),
                    "output_path": str(output_path),
                    "predicted_label": output_label,
                    "model_pred_label": model_label,
                    "confidence": confidence_value,
                    "all_probabilities": json.dumps(
                        {label: float(probs[index].item()) for index, label in enumerate(class_names)},
                        ensure_ascii=False,
                    ),
                    "clip_pred_label": clip_label,
                    "clip_confidence": clip_confidence,
                    "clip_probabilities": json.dumps(clip_probabilities, ensure_ascii=False),
                    "decision_reason": decision_reason,
                    "action": action,
                    "timestamp": timestamp,
                }
            )

    write_csv(
        rows,
        args.output_dir / "predictions.csv",
        fieldnames=[
            "original_path",
            "output_path",
            "predicted_label",
            "model_pred_label",
            "confidence",
            "all_probabilities",
            "clip_pred_label",
            "clip_confidence",
            "clip_probabilities",
            "decision_reason",
            "action",
            "timestamp",
        ],
    )
    LOGGER.info("Saved %s", args.output_dir / "predictions.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
