#!/usr/bin/env python3
"""Predict the fruit class for a single image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from fruitclassifier.engine import get_device, load_checkpoint
from fruitclassifier.transforms import build_eval_transform

BASE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify one fruit image.")
    parser.add_argument("image", type=Path, help="Path to a JPG/PNG image.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=BASE_DIR / "outputs" / "fruit_cnn.pt",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")

    device = get_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    classes = tuple(payload["classes"])
    config = payload["config"]
    transform = build_eval_transform(
        int(config.get("image_size", 64)),
        tuple(config.get("mean", (0.5, 0.5, 0.5))),
        tuple(config.get("std", (0.5, 0.5, 0.5))),
    )

    with Image.open(args.image) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()

    top_k = min(args.top_k, len(classes))
    values, indices = torch.topk(probabilities, top_k)
    print(f"Image: {args.image}")
    for rank, (probability, index) in enumerate(zip(values, indices), start=1):
        print(f"{rank}. {classes[int(index)]:<10} {float(probability):.2%}")


if __name__ == "__main__":
    main()
