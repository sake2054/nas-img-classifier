from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from torch.utils.data import Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS, default_loader

from utils_io import load_json

DEFAULT_CLASS_NAMES = ["screenshot", "document", "food", "people", "place", "object"]


def load_class_names(metadata_path: str | Path = "metadata/class_names.json") -> list[str]:
    path = Path(metadata_path)
    if path.exists():
        class_names = load_json(path)
        if isinstance(class_names, list) and all(isinstance(item, str) for item in class_names):
            return class_names
    return DEFAULT_CLASS_NAMES.copy()


class ProjectImageFolder(Dataset):
    """ImageFolder with a fixed class order.

    torchvision ImageFolder sorts class folders alphabetically by default. This
    wrapper keeps the project label order from metadata/class_names.json.
    """

    def __init__(
        self,
        root: str | Path,
        class_names: Sequence[str] | None = None,
        extra_classes: Sequence[str] | None = None,
        ignore_classes: Sequence[str] | None = None,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        loader: Callable = default_loader,
        **kwargs,
    ) -> None:
        if kwargs:
            raise TypeError(f"Unsupported ProjectImageFolder kwargs: {sorted(kwargs)}")
        self.root = Path(root)
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader
        self.project_class_names = list(class_names or DEFAULT_CLASS_NAMES)
        self.extra_classes = list(extra_classes or [])
        self.ignore_classes = set(ignore_classes or [])
        self.classes, self.class_to_idx = self.find_classes(str(self.root))
        self.samples = self._make_dataset()
        if not self.samples:
            raise FileNotFoundError(f"No images found in supported class folders under {self.root}")
        self.imgs = self.samples
        self.targets = [target for _, target in self.samples]

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        available = {
            path.name
            for path in Path(directory).iterdir()
            if path.is_dir() and path.name not in self.ignore_classes
        }
        classes = [name for name in self.project_class_names if name in available]
        classes.extend(name for name in self.extra_classes if name in available and name not in classes)

        if not classes:
            raise FileNotFoundError(f"No supported class folders found in {directory}")

        class_to_idx = {class_name: index for index, class_name in enumerate(classes)}
        return classes, class_to_idx

    def _make_dataset(self) -> list[tuple[str, int]]:
        samples: list[tuple[str, int]] = []
        extensions = tuple(extension.lower() for extension in IMG_EXTENSIONS) + (".heic", ".heif")
        for class_name in self.classes:
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                continue
            class_index = self.class_to_idx[class_name]
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in extensions:
                    samples.append((str(path), class_index))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target
