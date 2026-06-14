from __future__ import annotations

from torchvision import transforms


def _weights_for_model(model_name: str):
    from torchvision import models

    if model_name == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.DEFAULT
    if model_name == "resnet18":
        return models.ResNet18_Weights.DEFAULT
    if model_name == "mobilenet_v3_large":
        return models.MobileNet_V3_Large_Weights.DEFAULT
    raise ValueError(f"Unsupported model_name: {model_name}")


def _imagenet_normalization(model_name: str) -> tuple[list[float], list[float]]:
    try:
        eval_transform = _weights_for_model(model_name).transforms()
        mean = list(getattr(eval_transform, "mean"))
        std = list(getattr(eval_transform, "std"))
        return mean, std
    except Exception:
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_train_transforms(model_name: str, horizontal_flip: bool = False):
    """Conservative train transforms.

    TODO: Review whether horizontal flipping is acceptable for your own data.
    It is disabled by default because screenshots/documents can be harmed.
    """
    mean, std = _imagenet_normalization(model_name)
    transform_list = [
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05, hue=0.02),
        transforms.RandomRotation(degrees=5),
    ]
    if horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    transform_list.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(transform_list)


def get_eval_transforms(model_name: str):
    """Use pretrained weights' eval preprocessing where torchvision exposes it."""
    try:
        return _weights_for_model(model_name).transforms()
    except Exception:
        mean, std = _imagenet_normalization(model_name)
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
