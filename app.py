#!/usr/bin/env python3
"""Flask web app for fruit image classification."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image
from flask import Flask, render_template, request, jsonify

from fruitclassifier.engine import get_device, load_checkpoint
from fruitclassifier.transforms import build_eval_transform

app = Flask(__name__)

# Load model at startup
MODEL_PATH = Path("outputs/fruit_cnn.pt")


def load_model():
    """Load the trained model and class labels."""
    if MODEL_PATH.is_file():
        model, payload = load_checkpoint(MODEL_PATH, device=get_device("cpu"))
        classes = tuple(payload["classes"])
        config = payload["config"]
        image_size = int(config.get("image_size", 64))
        mean = tuple(config.get("mean", (0.5, 0.5, 0.5)))
        std = tuple(config.get("std", (0.5, 0.5, 0.5)))
        return model, classes, image_size, mean, std
    # Fallback default classes
    return None, ["apple", "banana", "orange"], 64, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


model, classes, IMAGE_SIZE, MEAN, STD = load_model()


def predict_image(image: Image.Image):
    """Predict fruit class from a PIL Image."""
    transform = build_eval_transform(IMAGE_SIZE, MEAN, STD)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(get_device("cpu"))

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()

    top_k = min(3, len(classes))
    values, indices = torch.topk(probabilities, top_k)

    results = []
    for rank, (prob, idx) in enumerate(zip(values, indices), start=1):
        class_name = classes[int(idx)]
        percent = float(prob) * 100
        results.append({"rank": rank, "class": class_name, "probability": percent})

    return results


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html", classes=classes)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle image prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        image = Image.open(file).convert("RGB")
        results = predict_image(image)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)