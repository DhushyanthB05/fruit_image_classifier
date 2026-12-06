#!/usr/bin/env python3
"""Evaluate a trained checkpoint and create report assets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from fruitclassifier.data import FruitDataset, collect_samples
from fruitclassifier.engine import evaluate, get_device, load_checkpoint, set_seed
from fruitclassifier.metrics import (
    classification_report,
    confusion_matrix,
    format_confusion_matrix,
    macro_f1,
    per_class_metrics,
)
from fruitclassifier.transforms import build_eval_transform
from fruitclassifier.visualize import (
    save_confusion_matrix_svg,
    save_sample_predictions,
)

BASE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the fruit CNN.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=BASE_DIR / "outputs" / "fruit_cnn.pt",
    )
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data" / "fruits")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, payload = load_checkpoint(args.checkpoint, device=device)
    classes = tuple(payload["classes"])
    config = payload["config"]
    image_size = int(config.get("image_size", 64))
    mean = tuple(config.get("mean", (0.5, 0.5, 0.5)))
    std = tuple(config.get("std", (0.5, 0.5, 0.5)))

    test_samples = collect_samples(args.data_dir / "test", classes)
    test_dataset = FruitDataset(
        test_samples,
        classes,
        transform=build_eval_transform(image_size, mean, std),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    matrix = confusion_matrix(metrics["targets"], metrics["predictions"], len(classes))
    per_class = per_class_metrics(matrix, classes)
    report = classification_report(matrix, classes)
    matrix_text = format_confusion_matrix(matrix, classes)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test images: {len(test_dataset)}")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Macro F1   : {macro_f1(per_class):.4f}")
    print()
    print(report)
    print()
    print(matrix_text)

    result = {
        "checkpoint": args.checkpoint.name,
        "accuracy": metrics["accuracy"],
        "macro_f1": macro_f1(per_class),
        "loss": metrics["loss"],
        "classes": list(classes),
        "per_class": per_class,
        "confusion_matrix": matrix,
        "support": len(test_dataset),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (args.output_dir / "confusion_matrix.txt").write_text(
        matrix_text + "\n", encoding="utf-8"
    )
    save_confusion_matrix_svg(matrix, classes, args.output_dir / "confusion_matrix.svg")

    rng = random.Random(args.seed)
    count = min(args.samples, len(test_dataset))
    indices = sorted(rng.sample(range(len(test_dataset)), count))
    chosen_samples = [test_dataset.samples[i] for i in indices]
    chosen_predictions = [metrics["predictions"][i] for i in indices]
    chosen_confidences = [
        float(metrics["probabilities"][i][metrics["predictions"][i]]) for i in indices
    ]
    save_sample_predictions(
        chosen_samples,
        chosen_predictions,
        chosen_confidences,
        classes,
        args.output_dir / "sample_predictions.png",
    )

    print()
    print(f"Saved metrics to {args.output_dir / 'metrics.json'}")
    print(f"Saved sample grid to {args.output_dir / 'sample_predictions.png'}")


if __name__ == "__main__":
    main()
