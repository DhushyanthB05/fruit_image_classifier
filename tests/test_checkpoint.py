from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from fruitclassifier.engine import load_checkpoint, save_checkpoint
from fruitclassifier.model import FruitCNN


class CheckpointTests(unittest.TestCase):
    def test_save_and_load_round_trip(self) -> None:
        torch.manual_seed(3)
        model = FruitCNN(num_classes=3).eval()
        image = torch.randn(1, 3, 64, 64)
        with torch.inference_mode():
            expected = model(image)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            save_checkpoint(
                path,
                model,
                classes=("apple", "banana", "orange"),
                config={"image_size": 64, "dropout": 0.35, "mean": [0.5, 0.5, 0.5]},
                metrics={"best_val_accuracy": 0.9},
            )
            loaded, payload = load_checkpoint(path, device="cpu")

        with torch.inference_mode():
            actual = loaded(image)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))
        self.assertEqual(payload["classes"], ["apple", "banana", "orange"])
        self.assertEqual(payload["config"]["image_size"], 64)


if __name__ == "__main__":
    unittest.main()
