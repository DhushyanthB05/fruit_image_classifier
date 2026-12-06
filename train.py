#!/usr/bin/env python3
"""Train the fruit CNN and save the best checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fruitclassifier.data import make_datasets, make_loaders
from fruitclassifier.engine import (
    evaluate,
    get_device,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)
from fruitclassifier.model import FruitCNN, count_parameters
from fruitclassifier.transforms import DEFAULT_MEAN, DEFAULT_STD
from fruitclassifier.visualize import save_training_curves

BASE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a CNN on the fruit dataset.")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data" / "fruits")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bundle = make_datasets(
        args.data_dir,
        image_size=args.image_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
    )
    train_loader, val_loader, _ = make_loaders(
        bundle,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    print(f"Classes : {', '.join(bundle.classes)}")
    for split, counts in bundle.summary.items():
        print(f"{split:<7}: {sum(counts.values()):4d} images {counts}")
    print(f"Device  : {device}")

    model = FruitCNN(num_classes=len(bundle.classes), dropout=args.dropout).to(device)
    print(f"Params  : {count_parameters(model):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history: list[dict[str, Any]] = []
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = args.output_dir / "fruit_cnn.pt"

    config = {
        "image_size": args.image_size,
        "mean": list(DEFAULT_MEAN),
        "std": list(DEFAULT_STD),
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "epochs": args.epochs,
    }

    print()
    print(f"{'Epoch':>5} {'Train loss':>11} {'Train acc':>10} {'Val loss':>9} {'Val acc':>8} {'LR':>9}")
    print("-" * 58)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["accuracy"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"{epoch:>5} {row['train_loss']:>11.4f} {row['train_accuracy']:>10.3f} "
            f"{row['val_loss']:>9.4f} {row['val_accuracy']:>8.3f} {row['lr']:>9.2e}"
        )

        improved = val_metrics["accuracy"] > best_val_accuracy or (
            val_metrics["accuracy"] == best_val_accuracy
            and val_metrics["loss"] < best_val_loss
        )
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                bundle.classes,
                config,
                {
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    history_path = args.output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curves(history, args.output_dir / "training_curves.svg")

    print()
    print(f"Best validation accuracy: {best_val_accuracy:.4f} (epoch {best_epoch})")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History   : {history_path}")


if __name__ == "__main__":
    main()
