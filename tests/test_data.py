from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fruitclassifier.data import (
    FruitDataset,
    collect_samples,
    make_datasets,
    make_loaders,
)


def create_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color).save(path)


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for split, count in (("train", 4), ("test", 2)):
            for label, fruit in enumerate(("apple", "banana")):
                for index in range(count):
                    create_image(
                        self.root / split / fruit / f"{index}.png",
                        (40 * label + 20, 100, 150),
                    )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_collect_samples_labels_are_sorted(self) -> None:
        samples = collect_samples(self.root / "train", ["apple", "banana"])
        self.assertEqual(len(samples), 8)
        self.assertEqual({label for _, label in samples}, {0, 1})

    def test_missing_class_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            collect_samples(self.root / "train", ["apple", "orange"])

    def test_train_validation_test_split_sizes(self) -> None:
        bundle = make_datasets(
            self.root,
            image_size=32,
            val_fraction=0.25,
            seed=1,
            augment=False,
        )
        self.assertEqual(bundle.classes, ("apple", "banana"))
        self.assertEqual(len(bundle.train), 6)
        self.assertEqual(len(bundle.val), 2)
        self.assertEqual(len(bundle.test), 4)
        self.assertEqual(bundle.train.class_counts, {"apple": 3, "banana": 3})

    def test_split_is_reproducible(self) -> None:
        first = make_datasets(self.root, val_fraction=0.25, seed=7, augment=False)
        second = make_datasets(self.root, val_fraction=0.25, seed=7, augment=False)
        self.assertEqual(
            [path for path, _ in first.train.samples],
            [path for path, _ in second.train.samples],
        )
        self.assertEqual(
            [path for path, _ in first.val.samples],
            [path for path, _ in second.val.samples],
        )

    def test_dataset_without_transform_returns_pil_image(self) -> None:
        samples = collect_samples(self.root / "test", ["apple", "banana"])
        dataset = FruitDataset(samples, ["apple", "banana"])
        image, label = dataset[0]
        self.assertIsInstance(image, Image.Image)
        self.assertIn(label, {0, 1})

    def test_loaders_iterate(self) -> None:
        bundle = make_datasets(self.root, image_size=32, val_fraction=0.25, seed=2)
        train_loader, val_loader, test_loader = make_loaders(bundle, batch_size=2)
        images, labels = next(iter(train_loader))
        self.assertEqual(tuple(images.shape[1:]), (3, 32, 32))
        self.assertEqual(len(labels), 2)
        self.assertGreater(len(val_loader), 0)
        self.assertGreater(len(test_loader), 0)


if __name__ == "__main__":
    unittest.main()
