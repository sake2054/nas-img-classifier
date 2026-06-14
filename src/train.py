from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from dataset_utils import ProjectImageFolder, load_class_names
from models import build_model, count_parameters
from transforms import get_eval_transforms, get_train_transforms
from utils_io import ensure_dir, set_seed, write_csv

LOGGER = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a supervised image classifier.")
    parser.add_argument("--model_name", choices=["efficientnet_b0", "resnet18", "mobilenet_v3_large"], required=True)
    parser.add_argument("--data_root", default="data_public", type=Path)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--weight_decay", default=0.0001, type=float)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output_dir", default="models", type=Path)
    parser.add_argument("--results_dir", default="results", type=Path)
    parser.add_argument("--report_assets_dir", default="report_assets", type=Path)
    parser.add_argument("--freeze_backbone_epochs", default=2, type=int)
    parser.add_argument("--patience", default=5, type=int)
    parser.add_argument(
        "--checkpoint_epochs",
        default="",
        help="Comma-separated epochs to save exact-epoch checkpoints, e.g. 1,5,10,15.",
    )
    parser.add_argument("--skip_training_curve", action="store_true")
    parser.add_argument("--cache_backbone_features", action="store_true")
    parser.add_argument("--feature_batch_size", default=1024, type=int)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable

    if model_name == "resnet18":
        modules = [model.fc]
    else:
        modules = [model.classifier]

    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable parameters found.")
    return torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=weight_decay)


def parse_checkpoint_epochs(value: str) -> set[int]:
    if not value.strip():
        return set()
    epochs: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        epoch = int(item)
        if epoch < 1:
            raise ValueError(f"checkpoint epochs must be positive: {epoch}")
        epochs.add(epoch)
    return epochs


def classifier_module(model: nn.Module, model_name: str) -> nn.Module:
    if model_name == "resnet18":
        return model.fc
    return model.classifier


def extract_backbone_features(model: nn.Module, model_name: str, images: torch.Tensor) -> torch.Tensor:
    if model_name == "resnet18":
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)

    x = model.features(images)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def extract_feature_dataset(
    model: nn.Module,
    model_name: str,
    dataset: ProjectImageFolder,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    desc: str,
) -> TensorDataset:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for images, batch_targets in tqdm(loader, desc=desc, leave=False):
            batch_features = extract_backbone_features(model, model_name, images.to(device))
            features.append(batch_features.detach().cpu())
            targets.append(batch_targets.detach().cpu())
    return TensorDataset(torch.cat(features, dim=0), torch.cat(targets, dim=0))


def run_feature_epoch(
    classifier: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    classifier.train(is_train)
    running_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    progress = tqdm(loader, desc="train_head" if is_train else "eval_head", leave=False)
    for features, targets in progress:
        features = features.to(device)
        targets = targets.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = classifier(features)
            loss = criterion(logits, targets)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = features.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        all_targets.extend(targets.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    total = max(len(all_targets), 1)
    return {
        "loss": running_loss / total,
        "accuracy": accuracy_score(all_targets, all_preds) if all_targets else 0.0,
        "macro_f1": f1_score(all_targets, all_preds, average="macro", zero_division=0) if all_targets else 0.0,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    progress = tqdm(loader, desc="train" if is_train else "eval", leave=False)
    for images, targets in progress:
        images = images.to(device)
        targets = targets.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, targets)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        all_targets.extend(targets.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    total = max(len(all_targets), 1)
    return {
        "loss": running_loss / total,
        "accuracy": accuracy_score(all_targets, all_preds) if all_targets else 0.0,
        "macro_f1": f1_score(all_targets, all_preds, average="macro", zero_division=0) if all_targets else 0.0,
    }


def save_training_curve(history: list[dict[str, float]], model_name: str, output_dir: Path) -> None:
    ensure_dir(output_dir)
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_macro_f1"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="val")
    axes[1].set_title("Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"training_curve_{model_name}.png", dpi=220)
    plt.close(fig)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    class_names = load_class_names()

    train_dir = args.data_root / "train"
    val_dir = args.data_root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected train/val folders under {args.data_root}")

    train_transform = get_eval_transforms(args.model_name) if args.cache_backbone_features else get_train_transforms(args.model_name)
    train_dataset = ProjectImageFolder(train_dir, class_names=class_names, transform=train_transform)
    val_dataset = ProjectImageFolder(val_dir, class_names=class_names, transform=get_eval_transforms(args.model_name))
    if train_dataset.classes != class_names:
        raise ValueError(f"Training classes must match metadata/class_names.json. Found: {train_dataset.classes}")
    missing_train_classes = [class_names[index] for index in range(len(class_names)) if index not in set(train_dataset.targets)]
    if missing_train_classes:
        raise ValueError(f"Training split has no images for classes: {missing_train_classes}")
    missing_val_classes = [class_names[index] for index in range(len(class_names)) if index not in set(val_dataset.targets)]
    if missing_val_classes:
        raise ValueError(f"Validation split has no images for classes: {missing_val_classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model_name, num_classes=len(class_names), pretrained=True).to(device)
    if args.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, args.model_name, trainable=False)
    LOGGER.info("Using device=%s, trainable_parameters=%s", device, count_parameters(model))

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    ensure_dir(args.output_dir)
    ensure_dir(args.results_dir)
    ensure_dir(args.report_assets_dir)

    best_metric = -math.inf
    best_val_loss = math.inf
    no_improvement = 0
    history: list[dict[str, float]] = []
    checkpoint_path = args.output_dir / f"{args.model_name}_best.pt"
    checkpoint_epochs = parse_checkpoint_epochs(args.checkpoint_epochs)
    start_time = time.time()

    if args.cache_backbone_features:
        LOGGER.info("Caching frozen backbone features for faster classifier-head training.")
        set_backbone_trainable(model, args.model_name, trainable=False)
        optimizer = build_optimizer(model, args.lr, args.weight_decay)
        train_feature_dataset = extract_feature_dataset(
            model=model,
            model_name=args.model_name,
            dataset=train_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            desc="cache_train",
        )
        val_feature_dataset = extract_feature_dataset(
            model=model,
            model_name=args.model_name,
            dataset=val_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            desc="cache_val",
        )
        train_feature_loader = DataLoader(
            train_feature_dataset,
            batch_size=args.feature_batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_feature_loader = DataLoader(
            val_feature_dataset,
            batch_size=args.feature_batch_size,
            shuffle=False,
            num_workers=0,
        )
        classifier = classifier_module(model, args.model_name)

        for epoch in range(1, args.epochs + 1):
            LOGGER.info("Epoch %s/%s", epoch, args.epochs)
            train_metrics = run_feature_epoch(classifier, train_feature_loader, criterion, device, optimizer)
            val_metrics = run_feature_epoch(classifier, val_feature_loader, criterion, device, optimizer=None)
            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            history.append(row)
            write_csv(history, args.results_dir / f"history_{args.model_name}.csv")

            checkpoint_payload = {
                "model_name": args.model_name,
                "state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": len(class_names),
                "preprocessing_info": {
                    "input_size": 224,
                    "weights": "torchvision_default",
                    "train_horizontal_flip": False,
                    "cache_backbone_features": True,
                },
                "epoch": epoch,
                "train_args": vars(args),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
            }

            if epoch in checkpoint_epochs:
                epoch_checkpoint_path = args.output_dir / f"{args.model_name}_epoch{epoch}.pt"
                torch.save(checkpoint_payload, epoch_checkpoint_path)
                LOGGER.info("Saved epoch checkpoint to %s.", epoch_checkpoint_path)

            if not args.skip_training_curve:
                try:
                    save_training_curve(history, args.model_name, args.report_assets_dir)
                except Exception as exc:
                    LOGGER.warning("Could not save training curve: %s", exc)

            improved = val_metrics["macro_f1"] > best_metric or (
                math.isclose(val_metrics["macro_f1"], best_metric) and val_metrics["loss"] < best_val_loss
            )
            if improved:
                best_metric = val_metrics["macro_f1"]
                best_val_loss = val_metrics["loss"]
                no_improvement = 0
                best_payload = dict(checkpoint_payload)
                best_payload["best_metric"] = best_metric
                best_payload["best_val_loss"] = best_val_loss
                torch.save(best_payload, checkpoint_path)
                LOGGER.info("Saved best checkpoint to %s (val_macro_f1=%.4f).", checkpoint_path, best_metric)
            else:
                no_improvement += 1
                LOGGER.info("No improvement for %s epoch(s).", no_improvement)
                if no_improvement >= args.patience:
                    LOGGER.info("Early stopping triggered.")
                    break

        LOGGER.info("Training finished in %.1f seconds. Best val macro F1=%.4f.", time.time() - start_time, best_metric)
        return 0

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1 and args.freeze_backbone_epochs > 0:
            LOGGER.info("Unfreezing backbone at epoch %s.", epoch)
            set_backbone_trainable(model, args.model_name, trainable=True)
            optimizer = build_optimizer(model, args.lr, args.weight_decay)

        LOGGER.info("Epoch %s/%s", epoch, args.epochs)
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        write_csv(history, args.results_dir / f"history_{args.model_name}.csv")

        checkpoint_payload = {
            "model_name": args.model_name,
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "num_classes": len(class_names),
            "preprocessing_info": {
                "input_size": 224,
                "weights": "torchvision_default",
                "train_horizontal_flip": False,
            },
            "epoch": epoch,
            "train_args": vars(args),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
        }

        if epoch in checkpoint_epochs:
            epoch_checkpoint_path = args.output_dir / f"{args.model_name}_epoch{epoch}.pt"
            torch.save(checkpoint_payload, epoch_checkpoint_path)
            LOGGER.info("Saved epoch checkpoint to %s.", epoch_checkpoint_path)

        if not args.skip_training_curve:
            try:
                save_training_curve(history, args.model_name, args.report_assets_dir)
            except Exception as exc:
                LOGGER.warning("Could not save training curve: %s", exc)

        improved = val_metrics["macro_f1"] > best_metric or (
            math.isclose(val_metrics["macro_f1"], best_metric) and val_metrics["loss"] < best_val_loss
        )
        if improved:
            best_metric = val_metrics["macro_f1"]
            best_val_loss = val_metrics["loss"]
            no_improvement = 0
            best_payload = dict(checkpoint_payload)
            best_payload["best_metric"] = best_metric
            best_payload["best_val_loss"] = best_val_loss
            torch.save(best_payload, checkpoint_path)
            LOGGER.info("Saved best checkpoint to %s (val_macro_f1=%.4f).", checkpoint_path, best_metric)
        else:
            no_improvement += 1
            LOGGER.info("No improvement for %s epoch(s).", no_improvement)
            if no_improvement >= args.patience:
                LOGGER.info("Early stopping triggered.")
                break

    LOGGER.info("Training finished in %.1f seconds. Best val macro F1=%.4f.", time.time() - start_time, best_metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
