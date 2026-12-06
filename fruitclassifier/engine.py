"""Training/evaluation loops, reproducibility helpers and checkpoints."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import accuracy
from .model import FruitCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    targets: list[int] = []
    predictions: list[int] = []
    probabilities: list[torch.Tensor] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.append(torch.softmax(logits, dim=1).cpu())

    probs = torch.cat(probabilities) if probabilities else torch.empty(0)
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": accuracy(targets, predictions),
        "targets": targets,
        "predictions": predictions,
        "probabilities": probs,
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    classes: tuple[str, ...] | list[str],
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "classes": list(classes),
        "config": config,
        "metrics": metrics,
        "model_state": model.state_dict(),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[FruitCNN, dict[str, Any]]:
    payload = torch.load(
        Path(path), map_location=device, weights_only=True
    )
    config = payload["config"]
    model = FruitCNN(
        num_classes=len(payload["classes"]),
        dropout=float(config.get("dropout", 0.35)),
    )
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload
