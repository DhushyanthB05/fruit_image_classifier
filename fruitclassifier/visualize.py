"""Lightweight SVG/PNG report assets generated with the standard library."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

COLORS = {
    "train": "#1b64f2",
    "val": "#e8590c",
    "grid": "#dbe5f3",
    "text": "#14213d",
    "muted": "#64748b",
}


def save_training_curves(history: Sequence[dict[str, Any]], path: str | Path) -> None:
    """Draw loss and accuracy curves as a standalone SVG."""
    width, height = 860, 340
    panel_width, panel_height = 360, 220
    left_x, right_x, top_y = 70, 480, 60

    def points(values: Sequence[float], x0: int, y0: int, w: int, h: int,
               low: float, high: float) -> str:
        if not values:
            return ""
        span = high - low or 1.0
        step = w / max(1, len(values) - 1)
        return " ".join(
            f"{x0 + i * step:.1f},{y0 + h - ((value - low) / span) * h:.1f}"
            for i, value in enumerate(values)
        )

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_accuracy"] for row in history]
    val_acc = [row["val_accuracy"] for row in history]

    loss_low = min(train_loss + val_loss)
    loss_high = max(train_loss + val_loss)
    acc_low = min(train_acc + val_acc)
    acc_high = max(train_acc + val_acc)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left_x}" y="30" font-family="Arial, sans-serif" font-size="16" '
        f'font-weight="700" fill="{COLORS["text"]}">Fruit CNN training curves</text>',
    ]

    for x, title, values_a, values_b, low, high, label_a, label_b in [
        (left_x, "Loss", train_loss, val_loss, loss_low, loss_high, "train", "validation"),
        (right_x, "Accuracy", train_acc, val_acc, acc_low, acc_high, "train", "validation"),
    ]:
        parts.extend(
            [
                f'<text x="{x}" y="{top_y - 12}" font-family="Arial, sans-serif" '
                f'font-size="13" font-weight="700" fill="{COLORS["text"]}">{title}</text>',
                f'<rect x="{x}" y="{top_y}" width="{panel_width}" height="{panel_height}" '
                f'fill="none" stroke="{COLORS["grid"]}"/>',
                f'<polyline fill="none" stroke="{COLORS["train"]}" stroke-width="2.5" '
                f'points="{points(values_a, x, top_y, panel_width, panel_height, low, high)}"/>',
                f'<polyline fill="none" stroke="{COLORS["val"]}" stroke-width="2.5" '
                f'points="{points(values_b, x, top_y, panel_width, panel_height, low, high)}"/>',
                f'<text x="{x}" y="{top_y + panel_height + 22}" font-family="Arial, sans-serif" '
                f'font-size="11" fill="{COLORS["muted"]}">epoch 1</text>',
                f'<text x="{x + panel_width - 45}" y="{top_y + panel_height + 22}" '
                f'font-family="Arial, sans-serif" font-size="11" '
                f'fill="{COLORS["muted"]}">epoch {epochs[-1] if epochs else 1}</text>',
                f'<rect x="{x}" y="{top_y + panel_height + 34}" width="10" height="10" '
                f'fill="{COLORS["train"]}"/>',
                f'<text x="{x + 15}" y="{top_y + panel_height + 43}" '
                f'font-family="Arial, sans-serif" font-size="11" '
                f'fill="{COLORS["muted"]}">{label_a}</text>',
                f'<rect x="{x + 65}" y="{top_y + panel_height + 34}" width="10" height="10" '
                f'fill="{COLORS["val"]}"/>',
                f'<text x="{x + 80}" y="{top_y + panel_height + 43}" '
                f'font-family="Arial, sans-serif" font-size="11" '
                f'fill="{COLORS["muted"]}">{label_b}</text>',
            ]
        )

    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def save_confusion_matrix_svg(
    matrix: list[list[int]], class_names: Sequence[str], path: str | Path
) -> None:
    cell = 76
    margin_left, margin_top = 110, 60
    width = margin_left + cell * len(class_names) + 30
    height = margin_top + cell * len(class_names) + 30
    maximum = max((max(row) for row in matrix), default=1) or 1

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_left}" y="26" font-family="Arial, sans-serif" font-size="15" '
        f'font-weight="700" fill="{COLORS["text"]}">Confusion matrix (test set)</text>',
    ]
    for col, name in enumerate(class_names):
        parts.append(
            f'<text x="{margin_left + col * cell + cell / 2}" y="{margin_top - 10}" '
            f'text-anchor="middle" font-family="Arial, sans-serif" font-size="12" '
            f'fill="{COLORS["muted"]}">{name}</text>'
        )
    for row, name in enumerate(class_names):
        parts.append(
            f'<text x="{margin_left - 12}" y="{margin_top + row * cell + cell / 2 + 4}" '
            f'text-anchor="end" font-family="Arial, sans-serif" font-size="12" '
            f'fill="{COLORS["muted"]}">{name}</text>'
        )
        for col, value in enumerate(matrix[row]):
            intensity = value / maximum
            red = int(232 - 190 * intensity)
            green = int(240 - 90 * intensity)
            blue = int(255 - 100 * intensity)
            fill = f"rgb({red},{green},{blue})"
            parts.extend(
                [
                    f'<rect x="{margin_left + col * cell}" y="{margin_top + row * cell}" '
                    f'width="{cell - 4}" height="{cell - 4}" rx="8" fill="{fill}"/>',
                    f'<text x="{margin_left + col * cell + (cell - 4) / 2}" '
                    f'y="{margin_top + row * cell + (cell - 4) / 2 + 6}" '
                    f'text-anchor="middle" font-family="Arial, sans-serif" '
                    f'font-size="18" font-weight="700" fill="{COLORS["text"]}">{value}</text>',
                ]
            )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def save_sample_predictions(
    samples: Sequence[tuple[Path, int]],
    predictions: Sequence[int],
    confidences: Sequence[float],
    class_names: Sequence[str],
    path: str | Path,
    columns: int = 3,
) -> None:
    """Create a small contact sheet of test images with predicted labels."""
    tile, label_height = 150, 42
    rows = (len(samples) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * (tile + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for index, ((image_path, true_label), predicted, confidence) in enumerate(
        zip(samples, predictions, confidences)
    ):
        row, column = divmod(index, columns)
        x = column * tile
        y = row * (tile + label_height)
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((tile, tile))
            canvas.paste(image, (x, y))
        correct = int(true_label) == int(predicted)
        color = "#137333" if correct else "#b42318"
        draw.text(
            (x + 8, y + tile + 7),
            f"pred: {class_names[predicted]} ({confidence:.0%})",
            fill=color,
            font=font,
        )
        draw.text(
            (x + 8, y + tile + 23),
            f"true: {class_names[int(true_label)]}",
            fill="#475569",
            font=font,
        )
    canvas.save(path)
