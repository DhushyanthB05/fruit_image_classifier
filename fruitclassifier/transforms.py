"""PIL-based image transforms.

Torchvision is intentionally not required. These transforms cover the small
set of operations used by the project and are easy to explain in a report.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance

DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.5, 0.5, 0.5)


class Compose:
    def __init__(self, transforms: Sequence[Callable[[Any], Any]]):
        self.transforms = list(transforms)

    def __call__(self, value: Any) -> Any:
        for transform in self.transforms:
            value = transform(value)
        return value


class Resize:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.resize((self.size, self.size), Image.Resampling.BILINEAR)


class RandomHorizontalFlip:
    def __init__(self, probability: float = 0.5):
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.probability:
            return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image


class RandomRotation:
    def __init__(self, degrees: float = 15.0):
        self.degrees = degrees

    def __call__(self, image: Image.Image) -> Image.Image:
        angle = random.uniform(-self.degrees, self.degrees)
        return image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(255, 255, 255),
        )


class RandomResizedCrop:
    """Crop a random part of the image and resize it to a square."""

    def __init__(self, size: int, scale: tuple[float, float] = (0.8, 1.0)):
        self.size = size
        self.scale = scale

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        area = width * height
        target_area = area * random.uniform(*self.scale)
        aspect = random.uniform(3 / 4, 4 / 3)
        crop_width = int(round((target_area * aspect) ** 0.5))
        crop_height = int(round((target_area / aspect) ** 0.5))
        crop_width = min(width, max(1, crop_width))
        crop_height = min(height, max(1, crop_height))
        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        crop = image.crop((left, top, left + crop_width, top + crop_height))
        return crop.resize((self.size, self.size), Image.Resampling.BILINEAR)


class ColorJitter:
    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.brightness:
            factor = random.uniform(1 - self.brightness, 1 + self.brightness)
            image = ImageEnhance.Brightness(image).enhance(factor)
        if self.contrast:
            factor = random.uniform(1 - self.contrast, 1 + self.contrast)
            image = ImageEnhance.Contrast(image).enhance(factor)
        if self.saturation:
            factor = random.uniform(1 - self.saturation, 1 + self.saturation)
            image = ImageEnhance.Color(image).enhance(factor)
        return image


class ToTensor:
    """Convert a PIL RGB image to a float32 CHW tensor in the range [0, 1]."""

    def __call__(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)


class Normalize:
    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - self.mean) / self.std


def build_train_transform(
    image_size: int = 64,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> Compose:
    return Compose(
        [
            RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            RandomHorizontalFlip(0.5),
            RandomRotation(15),
            ColorJitter(0.2, 0.2, 0.2),
            ToTensor(),
            Normalize(mean, std),
        ]
    )


def build_eval_transform(
    image_size: int = 64,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> Compose:
    return Compose([Resize(image_size), ToTensor(), Normalize(mean, std)])
