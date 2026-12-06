from __future__ import annotations

import unittest

import torch

from fruitclassifier.model import FruitCNN, count_parameters


class ModelTests(unittest.TestCase):
    def test_output_shape_matches_number_of_classes(self) -> None:
        model = FruitCNN(num_classes=3)
        output = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 3))

    def test_works_with_different_input_sizes(self) -> None:
        model = FruitCNN(num_classes=3)
        for size in (32, 48, 96):
            output = model(torch.randn(1, 3, size, size))
            self.assertEqual(tuple(output.shape), (1, 3))

    def test_parameter_count_is_positive(self) -> None:
        model = FruitCNN(num_classes=3)
        self.assertGreater(count_parameters(model), 0)

    def test_eval_mode_is_deterministic(self) -> None:
        model = FruitCNN(num_classes=3).eval()
        image = torch.randn(1, 3, 64, 64)
        with torch.inference_mode():
            first = model(image)
            second = model(image)
        self.assertTrue(torch.allclose(first, second))


if __name__ == "__main__":
    unittest.main()
