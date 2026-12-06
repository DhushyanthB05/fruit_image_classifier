# Fruit Image Classifier with a CNN

A small, end-to-end fruit image classification project built with **PyTorch**.
It trains a convolutional neural network to distinguish **apple**, **banana**
and **orange** images, evaluates it with per-class metrics, and includes a
college-style report and viva notes.

The project uses a three-class subset of the **Fruits-360** dataset and does
not require torchvision: image transforms are implemented with PIL.

---

## Results at a glance

| Metric | Value |
|---|---:|
| Classes | 3 (apple, banana, orange) |
| Training images | 1,242 |
| Validation images | 219 |
| Test images | 490 |
| Model parameters | 94,083 |
| Validation accuracy | 100.00% |
| **Test accuracy** | **100.00%** |
| **Macro F1** | **1.000** |

The test set confusion matrix is perfectly diagonal:

```text
actual \ predicted   apple  banana  orange
apple        164       0       0
banana         0     166       0
orange         0       0     160
```

> The dataset has clean, studio-like images with mostly white backgrounds, so
> a perfect score is plausible but should not be read as real-world accuracy.
> See the limitations section.

---

## Features

- Custom CNN with three convolution blocks, batch normalisation, dropout and
  adaptive average pooling.
- Reproducible train/validation/test split with a fixed seed.
- Data augmentation: random resized crop, horizontal flip, rotation and colour
  jitter - all implemented with PIL.
- Training with AdamW, cross-entropy loss, learning-rate scheduling and early
  stopping.
- Evaluation with accuracy, per-class precision/recall/F1, macro F1 and a
  confusion matrix.
- Report assets generated automatically: training curves (SVG), confusion
  matrix (SVG/text) and a sample prediction grid (PNG).
- Single-image prediction with top-k probabilities.
- 28 unit tests and no torchvision dependency.

---

## Requirements

- Python **3.10+**
- PyTorch 2.2+
- NumPy
- Pillow

Install:

```bash
cd fruit-image-classifier
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a CPU-only PyTorch install:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy Pillow
```

---

## Quick start

```bash
# Train (uses the included dataset and writes to outputs/)
python train.py

# Evaluate the best checkpoint
python evaluate.py

# Predict one image
python predict.py data/fruits/test/banana/100_100.jpg

# Run all tests
python -m unittest discover -s tests -v
```

Useful training options:

```bash
python train.py --epochs 8 --batch-size 32 --image-size 64 --lr 0.001
python train.py --device cpu
```

The included `outputs/fruit_cnn.pt` checkpoint was trained with seed 42.
`predict.py` and `evaluate.py` work without retraining.

---

## Project structure

```text
fruit-image-classifier/
├── train.py                     # training CLI
├── evaluate.py                  # test metrics + report assets
├── predict.py                   # single-image inference
├── fruitclassifier/
│   ├── data.py                  # dataset, split and DataLoaders
│   ├── engine.py                # train/eval loops, seeds, checkpoints
│   ├── metrics.py               # accuracy, P/R/F1, confusion matrix
│   ├── model.py                 # FruitCNN
│   ├── transforms.py            # PIL-based augmentation pipeline
│   └── visualize.py             # SVG/PNG report assets
├── data/
│   ├── fruits/
│   │   ├── train/{apple,banana,orange}/
│   │   └── test/{apple,banana,orange}/
│   ├── README.md                # dataset attribution and counts
│   └── LICENSE_FRUITS360
├── outputs/
│   ├── fruit_cnn.pt             # trained checkpoint
│   ├── metrics.json
│   ├── confusion_matrix.svg
│   ├── sample_predictions.png
│   └── training_curves.svg
├── tests/                       # 28 unittest tests
├── docs/
│   ├── PROJECT_REPORT.md
│   └── VIVA_QUESTIONS.md
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dataset

Three classes from **Fruits-360**:

| Folder | Source class | Train | Test |
|---|---|---:|---:|
| `apple` | Apple Red 1 | 492 | 164 |
| `banana` | Banana | 490 | 166 |
| `orange` | Orange | 479 | 160 |

The training folder is split 85/15 into train/validation with seed 42. The test
folder is held out until final evaluation.

Images are RGB, 100 x 100 pixels, and are resized to 64 x 64 by the model
pipeline. See `data/README.md` for full attribution and the MIT dataset license.

---

## How it works

### 1. Preprocessing and augmentation

Training images go through:

```text
RandomResizedCrop(64, scale=0.8-1.0)
-> RandomHorizontalFlip
-> RandomRotation(±15°)
-> ColorJitter(brightness/contrast/saturation)
-> ToTensor
-> Normalize(mean=0.5, std=0.5)
```

Validation and test images use only `Resize(64) -> ToTensor -> Normalize`.
All transforms are implemented in `fruitclassifier/transforms.py` using PIL,
NumPy and PyTorch tensors.

### 2. CNN architecture

```text
Input: 3 x 64 x 64
  Conv2d(3 -> 32, 3x3) + BatchNorm + ReLU + MaxPool(2)
  Conv2d(32 -> 64, 3x3) + BatchNorm + ReLU + MaxPool(2)
  Conv2d(64 -> 128, 3x3) + BatchNorm + ReLU + MaxPool(2)
  AdaptiveAvgPool(1x1)
  Dropout(0.35)
  Linear(128 -> 3)
Output: 3 logits
```

Total trainable parameters: **94,083**.

### 3. Training

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 32 |
| Epochs | 12 |
| LR scheduler | ReduceLROnPlateau (mode=max, factor=0.5, patience=2) |
| Early stopping patience | 4 |
| Dropout | 0.35 |
| Seed | 42 |

The best checkpoint is selected by validation accuracy, with validation loss
as a tie-breaker. The included run selected epoch 11.

### 4. Inference

```bash
python predict.py data/fruits/test/orange/$(ls data/fruits/test/orange | head -n 1)
```

Example output:

```text
Image: data/fruits/test/banana/100_100.jpg
1. banana     99.98%
2. apple      0.01%
3. orange     0.01%
```

---

## Evaluation

`evaluate.py` computes metrics from scratch (no scikit-learn) and writes the
report assets:

```bash
python evaluate.py
```

```text
Test images: 490
Accuracy   : 1.0000
Macro F1   : 1.0000

Class        Precision   Recall      F1  Support
apple            1.000    1.000   1.000      164
banana           1.000    1.000   1.000      166
orange           1.000    1.000   1.000      160
```

The perfect score is helped by the dataset's clean white backgrounds and
balanced classes. A real-world deployment would need photos with cluttered
backgrounds, different lighting, occlusion and multiple fruit varieties.

---

## Tests

```bash
python -m unittest discover -s tests -v
```

The 28 tests cover:

- transform shapes, value ranges and augmentation;
- dataset discovery, class labels, deterministic splits and DataLoaders;
- CNN output shapes, parameter count and eval determinism;
- accuracy, confusion matrix, per-class metrics and macro F1;
- checkpoint save/load round-trip;
- train/evaluate loops;
- SVG/PNG report asset generation.

---

## Limitations and future work

- Only three classes and a single apple variety.
- Studio images with mostly white backgrounds; real-world photos are harder.
- No object detection or multi-fruit images.
- No transfer learning or hyper-parameter search.
- CPU training is fast here, but larger datasets would need a GPU.

Possible extensions: add more fruit classes, use transfer learning
(MobileNet/EfficientNet), collect real-world photos, add Grad-CAM
visualisations, export to ONNX, and deploy a small web demo.

---

## License and attribution

- Project code: MIT (see `LICENSE`).
- Dataset subset: Fruits-360, MIT, by Horea Mureșan and Mihai Oltean. See
  `data/LICENSE_FRUITS360` and `data/README.md`.
