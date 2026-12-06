from __future__ import annotations

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fruitclassifier.engine import evaluate, get_device, train_one_epoch
from fruitclassifier.model import FruitCNN


class EngineTests(unittest.TestCase):
    def test_train_and_evaluate_loops(self) -> None:
        torch.manual_seed(0)
        images = torch.randn(8, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        model = FruitCNN(num_classes=3)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        train_metrics = train_one_epoch(
            model, loader, criterion, optimizer, torch.device("cpu")
        )
        self.assertIn("loss", train_metrics)
        self.assertGreaterEqual(train_metrics["accuracy"], 0.0)
        self.assertLessEqual(train_metrics["accuracy"], 1.0)

        eval_metrics = evaluate(model, loader, criterion, torch.device("cpu"))
        self.assertEqual(len(eval_metrics["targets"]), 8)
        self.assertEqual(len(eval_metrics["predictions"]), 8)
        self.assertEqual(tuple(eval_metrics["probabilities"].shape), (8, 3))

    def test_explicit_device(self) -> None:
        self.assertEqual(str(get_device("cpu")), "cpu")


if __name__ == "__main__":
    unittest.main()
