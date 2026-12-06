from __future__ import annotations

import unittest

from PIL import Image

from fruitclassifier.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomRotation,
    Resize,
    ToTensor,
    build_eval_transform,
)


class TransformTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (120, 80), (200, 40, 30))

    def test_resize_returns_square_image(self) -> None:
        resized = Resize(64)(self.image)
        self.assertEqual(resized.size, (64, 64))

    def test_to_tensor_shape_and_range(self) -> None:
        tensor = ToTensor()(self.image)
        self.assertEqual(tuple(tensor.shape), (3, 80, 120))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_normalize_centers_values(self) -> None:
        tensor = ToTensor()(self.image)
        normalized = Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(tensor)
        self.assertGreaterEqual(float(normalized.min()), -1.0)
        self.assertLessEqual(float(normalized.max()), 1.0)

    def test_eval_transform_shape(self) -> None:
        tensor = build_eval_transform(32)(self.image)
        self.assertEqual(tuple(tensor.shape), (3, 32, 32))

    def test_augmentations_preserve_size(self) -> None:
        transform = Compose(
            [
                RandomHorizontalFlip(1.0),
                RandomRotation(15),
                ColorJitter(0.1, 0.1, 0.1),
                Resize(48),
            ]
        )
        output = transform(self.image)
        self.assertEqual(output.size, (48, 48))


if __name__ == "__main__":
    unittest.main()
