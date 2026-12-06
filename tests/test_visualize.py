from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fruitclassifier.visualize import (
    save_confusion_matrix_svg,
    save_sample_predictions,
    save_training_curves,
)


class VisualisationTests(unittest.TestCase):
    def test_training_curves_svg(self) -> None:
        history = [
            {"epoch": 1, "train_loss": 1.0, "val_loss": 0.9, "train_accuracy": 0.5, "val_accuracy": 0.55},
            {"epoch": 2, "train_loss": 0.6, "val_loss": 0.55, "train_accuracy": 0.75, "val_accuracy": 0.7},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "curves.svg"
            save_training_curves(history, path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("<svg", text)
        self.assertIn("Fruit CNN training curves", text)

    def test_confusion_matrix_svg(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "matrix.svg"
            save_confusion_matrix_svg([[5, 1], [0, 4]], ["apple", "banana"], path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("Confusion matrix", text)
        self.assertIn("apple", text)

    def test_sample_prediction_grid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for index, color in enumerate(((200, 20, 20), (220, 210, 20))):
                path = root / f"{index}.png"
                Image.new("RGB", (32, 32), color).save(path)
                paths.append((path, index))
            output = root / "grid.png"
            save_sample_predictions(
                paths,
                [0, 1],
                [0.95, 0.80],
                ["apple", "banana"],
                output,
            )
            self.assertTrue(output.is_file())
            with Image.open(output) as image:
                self.assertEqual(image.size, (450, 192))


if __name__ == "__main__":
    unittest.main()
