from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision import models


def build_model(model_name: str, num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """Build a supported classifier and replace its final classification layer."""
    # TODO: Confirm these backbones satisfy your course/project constraints.
    weights = None

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def estimate_model_file_size(path: str | Path) -> float:
    """Return checkpoint size in MiB."""
    file_path = Path(path)
    if not file_path.exists():
        return 0.0
    return file_path.stat().st_size / (1024 * 1024)
