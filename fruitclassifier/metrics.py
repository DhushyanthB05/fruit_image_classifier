"""Small, dependency-free classification metrics."""

from __future__ import annotations

from collections.abc import Sequence


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        return 0.0
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int | None = None,
) -> list[list[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if num_classes is None:
        values = list(y_true) + list(y_pred)
        num_classes = max(values) + 1 if values else 0
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual)][int(predicted)] += 1
    return matrix


def per_class_metrics(
    matrix: list[list[int]], class_names: Sequence[str]
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        false_positive = sum(
            matrix[row][index] for row in range(len(matrix)) if row != index
        )
        false_negative = sum(
            matrix[index][column]
            for column in range(len(matrix[index]))
            if column != index
        )
        support = sum(matrix[index])
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        rows.append(
            {
                "class": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def macro_f1(rows: Sequence[dict[str, float | int | str]]) -> float:
    if not rows:
        return 0.0
    return sum(float(row["f1"]) for row in rows) / len(rows)


def classification_report(
    matrix: list[list[int]], class_names: Sequence[str]
) -> str:
    rows = per_class_metrics(matrix, class_names)
    lines = [
        f"{'Class':<12} {'Precision':>9} {'Recall':>8} {'F1':>7} {'Support':>8}",
        "-" * 48,
    ]
    for row in rows:
        lines.append(
            f"{str(row['class']):<12} {float(row['precision']):>9.3f} "
            f"{float(row['recall']):>8.3f} {float(row['f1']):>7.3f} "
            f"{int(row['support']):>8}"
        )
    total_support = sum(sum(row) for row in matrix)
    lines.append("-" * 48)
    lines.append(f"{'Macro F1':<12} {macro_f1(rows):>27.3f}")
    lines.append(f"{'Support':<12} {total_support:>35}")
    return "\n".join(lines)


def format_confusion_matrix(
    matrix: list[list[int]], class_names: Sequence[str]
) -> str:
    width = max(8, max((len(name) for name in class_names), default=5) + 1)
    header = "actual \\ predicted".ljust(width) + "".join(
        name.rjust(width) for name in class_names
    )
    lines = [header]
    for name, row in zip(class_names, matrix):
        lines.append(name.ljust(width) + "".join(str(value).rjust(width) for value in row))
    return "\n".join(lines)


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
