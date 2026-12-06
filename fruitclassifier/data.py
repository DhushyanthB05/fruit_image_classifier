"""Dataset loading and reproducible train/validation/test splits."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    build_eval_transform,
    build_train_transform,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FruitDataset(Dataset):
    """A folder-derived image dataset with an optional transform."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        classes: list[str] | tuple[str, ...],
        transform=None,
    ):
        if not samples:
            raise ValueError("FruitDataset needs at least one image.")
        self.samples = list(samples)
        self.classes = list(classes)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, label

    @property
    def class_counts(self) -> dict[str, int]:
        counts = Counter(label for _, label in self.samples)
        return {name: counts[i] for i, name in enumerate(self.classes)}


@dataclass(frozen=True)
class DatasetBundle:
    train: FruitDataset
    val: FruitDataset
    test: FruitDataset
    classes: tuple[str, ...]

    @property
    def summary(self) -> dict[str, dict[str, int]]:
        return {
            "train": self.train.class_counts,
            "val": self.val.class_counts,
            "test": self.test.class_counts,
        }


def collect_samples(root: Path, classes: list[str] | tuple[str, ...]) -> list[tuple[Path, int]]:
    """Collect image paths for every class folder under *root*."""
    samples: list[tuple[Path, int]] = []
    for label, class_name in enumerate(classes):
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No images found in {class_dir}")
        samples.extend((path, label) for path in files)
    return samples


def make_datasets(
    data_dir: str | Path,
    image_size: int = 64,
    val_fraction: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> DatasetBundle:
    """Build train/validation/test datasets from ``data_dir/{train,test}``.

    The validation set is carved out of the training folder with a fixed seed,
    so the held-out test folder is never used for model selection.
    """
    data_path = Path(data_dir)
    train_root = data_path / "train"
    test_root = data_path / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            f"Expected {train_root} and {test_root} to exist."
        )

    classes = tuple(
        sorted(path.name for path in train_root.iterdir() if path.is_dir())
    )
    if not classes:
        raise ValueError(f"No class folders found in {train_root}")

    train_samples = collect_samples(train_root, classes)
    test_samples = collect_samples(test_root, classes)

    rng = random.Random(seed)
    rng.shuffle(train_samples)
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1).")
    val_size = int(round(len(train_samples) * val_fraction))
    if val_fraction > 0:
        val_size = max(1, val_size)
    val_samples = train_samples[:val_size]
    train_samples = train_samples[val_size:]
    if not train_samples:
        raise ValueError("The training split is empty after creating validation data.")

    train_transform = (
        build_train_transform(image_size, mean, std)
        if augment
        else build_eval_transform(image_size, mean, std)
    )
    eval_transform = build_eval_transform(image_size, mean, std)

    return DatasetBundle(
        train=FruitDataset(train_samples, classes, train_transform),
        val=FruitDataset(val_samples, classes, eval_transform),
        test=FruitDataset(test_samples, classes, eval_transform),
        classes=classes,
    )


def make_loaders(
    bundle: DatasetBundle,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        bundle.train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        bundle.val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        bundle.test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader
