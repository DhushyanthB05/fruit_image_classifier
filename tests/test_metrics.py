from __future__ import annotations

import unittest

from fruitclassifier.metrics import (
    accuracy,
    classification_report,
    confusion_matrix,
    format_confusion_matrix,
    macro_f1,
    per_class_metrics,
)


class MetricTests(unittest.TestCase):
    def test_accuracy(self) -> None:
        self.assertEqual(accuracy([0, 1, 2, 2], [0, 1, 1, 2]), 0.75)
        self.assertEqual(accuracy([], []), 0.0)

    def test_accuracy_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            accuracy([0, 1], [0])

    def test_confusion_matrix(self) -> None:
        matrix = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], num_classes=3)
        self.assertEqual(matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_per_class_metrics(self) -> None:
        matrix = [[8, 2], [1, 9]]
        rows = per_class_metrics(matrix, ["apple", "banana"])
        self.assertAlmostEqual(float(rows[0]["precision"]), 8 / 9)
        self.assertAlmostEqual(float(rows[0]["recall"]), 8 / 10)
        self.assertEqual(int(rows[1]["support"]), 10)

    def test_macro_f1(self) -> None:
        rows = [
            {"f1": 1.0},
            {"f1": 0.5},
        ]
        self.assertAlmostEqual(macro_f1(rows), 0.75)

    def test_zero_division_is_safe(self) -> None:
        rows = per_class_metrics([[0, 0], [0, 0]], ["a", "b"])
        self.assertEqual(float(rows[0]["precision"]), 0.0)
        self.assertEqual(float(rows[0]["f1"]), 0.0)

    def test_report_and_matrix_format(self) -> None:
        matrix = [[5, 1], [0, 4]]
        report = classification_report(matrix, ["apple", "banana"])
        text = format_confusion_matrix(matrix, ["apple", "banana"])
        self.assertIn("apple", report)
        self.assertIn("Macro F1", report)
        self.assertIn("actual", text)
        self.assertIn("banana", text)


if __name__ == "__main__":
    unittest.main()
