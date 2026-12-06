# Fruit Image Classification using a Convolutional Neural Network

**A mini-project report**

| | |
|---|---|
| **Submitted by** | [Student Name] |
| **Roll number** | [Roll Number] |
| **Course** | [Course / Branch] |
| **Semester** | [Semester] |
| **Guide** | [Guide Name] |
| **College** | [College Name] |
| **Academic year** | [Year] |

> This is a report template. Replace the bracketed fields with your own details.
> The dataset and contact details are educational/demo material.

---

## Abstract

Image classification is a core computer-vision task with applications in
agriculture, retail, quality control and smart inventory. This project builds a
convolutional neural network (CNN) that classifies fruit images into three
classes: **apple**, **banana** and **orange**.

The dataset is a three-class subset of the public **Fruits-360** dataset:
1,461 training images and 490 held-out test images. The training set is split
85/15 into training and validation sets with a fixed seed. Images are resized to
64 x 64 and augmented with random resized crops, horizontal flips, rotations
and colour jitter. A compact CNN with three convolution blocks, batch
normalisation, max pooling, adaptive average pooling and dropout is implemented
in PyTorch and trained from scratch on CPU.

The model has **94,083 trainable parameters**. It reached **100% validation
accuracy** and **100% test accuracy** with a **macro F1 score of 1.000**. The
confusion matrix is perfectly diagonal across 490 test images. These results
are strong but should be interpreted carefully: Fruits-360 images have clean,
studio-like backgrounds, so the task is easier than real-world fruit
recognition. The project also includes 28 unit tests, a prediction CLI and
automatically generated report assets (training curves, confusion matrix and
sample predictions).

**Keywords:** CNN, image classification, deep learning, PyTorch, fruits,
data augmentation, confusion matrix.

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Background and concepts](#2-background-and-concepts)
3. [Dataset](#3-dataset)
4. [System design](#4-system-design)
5. [Methodology](#5-methodology)
6. [Implementation](#6-implementation)
7. [Results and evaluation](#7-results-and-evaluation)
8. [Discussion](#8-discussion)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [Conclusion](#10-conclusion)
11. [References](#11-references)
12. [Appendix A - How to run](#appendix-a---how-to-run)

---

## 1. Introduction

### 1.1 Background

A convolutional neural network is a neural network designed for grid-like data
such as images. Instead of connecting every pixel to every neuron, a CNN slides
small learnable filters over the image. This gives the network two useful
properties:

- **local connectivity** - filters look at small neighbourhoods;
- **weight sharing** - the same filter is reused across the image.

Stacking convolution, non-linearity and pooling layers produces increasingly
abstract features: edges and colours in the first layers, then shapes and
object parts in deeper layers.

### 1.2 Problem statement

Given an RGB image of a fruit, predict one of three classes:

```text
apple, banana, orange
```

The system must train reproducibly, evaluate on unseen images, report
per-class performance, and make a single-image prediction at runtime.

### 1.3 Objectives

- Build a CNN from scratch using PyTorch.
- Use a small, real image dataset with a clean train/test split.
- Apply image augmentation without relying on torchvision.
- Train with a validation split and early stopping.
- Evaluate with accuracy, precision, recall, F1 and a confusion matrix.
- Generate report-ready visualisations.
- Test the data pipeline, model, metrics and checkpoint logic.

### 1.4 Scope

**Included:** three fruit classes, 64 x 64 RGB images, a custom CNN, CPU/GPU
training, augmentation, evaluation, prediction and documentation.

**Excluded:** object detection, multi-fruit scenes, video, transfer learning,
hyper-parameter search, web/mobile deployment and production monitoring.

---

## 2. Background and concepts

### 2.1 Convolution

A 2D convolution computes a feature map by sliding a kernel over the input:

```text
y[i, j] = Σ_m Σ_n x[i + m, j + n] · w[m, n] + b
```

For an input with `C_in` channels and a kernel of size `K x K`, a layer with
`C_out` filters has `C_out x C_in x K x K` weights plus `C_out` biases.

### 2.2 Pooling

Max pooling halves the spatial resolution and keeps the strongest activation in
each window. It reduces computation and makes features slightly more
translation-tolerant.

### 2.3 Batch normalisation

Batch normalisation standardises activations per mini-batch:

```text
x_hat = (x - μ_batch) / sqrt(σ²_batch + ε)
y     = γ · x_hat + β
```

It stabilises and speeds up training. The learnable parameters `γ` and `β`
restore representational capacity.

### 2.4 Activation functions

The ReLU activation is used in the convolution blocks:

```text
ReLU(x) = max(0, x)
```

It is cheap and avoids the vanishing-gradient behaviour of saturating
activations for positive inputs.

### 2.5 Dropout

Dropout randomly sets a fraction of activations to zero during training. This
reduces over-fitting and acts like an ensemble of smaller networks. At
inference time, dropout is disabled.

### 2.6 Softmax and cross-entropy

The final linear layer produces logits. Softmax converts them into a
probability distribution:

```text
p_i = exp(z_i) / Σ_j exp(z_j)
```

The training objective is cross-entropy:

```text
L = - (1 / N) Σ_i log p_{i, y_i}
```

where `y_i` is the true class.

### 2.7 Optimiser

AdamW is an adaptive optimiser with decoupled weight decay. It maintains
first- and second-moment estimates of the gradients and is a strong default for
small CNNs.

---

## 3. Dataset

### 3.1 Source

The project uses a subset of **Fruits-360** by Horea Mureșan and Mihai Oltean.
The upstream repository is MIT-licensed. The subset contains three classes:

| Folder | Fruits-360 class | Train images | Test images |
|---|---|---:|---:|
| `apple` | Apple Red 1 | 492 | 164 |
| `banana` | Banana | 490 | 166 |
| `orange` | Orange | 479 | 160 |
| **Total** | | **1,461** | **490** |

Images are RGB, 100 x 100 pixels, with one fruit per image and mostly white
studio backgrounds.

### 3.2 Splitting

The test folder is held out completely. The training folder is shuffled with
seed 42 and split:

```text
1,461 training images
  ├── 85% -> 1,242 training images
  └── 15% -> 219 validation images
```

The validation set is used for checkpoint selection and early stopping. The
test set is used only once, for final evaluation.

### 3.3 Class balance

The classes are almost balanced (apple 164, banana 166, orange 160 in test).
Accuracy is therefore a reasonable headline metric, but macro F1 is also
reported so each class contributes equally.

---

## 4. System design

### 4.1 Architecture

```text
                     +----------------------+
   image file -----> |  PIL image loader    |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |  transforms.py       |
                     |  resize / augment    |
                     |  ToTensor / normalize|
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |  data.py             |
                     |  train / val / test  |
                     |  DataLoader          |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |  model.py            |
                     |  FruitCNN            |
                     |  3 conv blocks       |
                     +----------+-----------+
                                |
              +-----------------+-----------------+
              |                                   |
              v                                   v
   +----------------------+            +----------------------+
   |  engine.py           |            |  metrics.py           |
   |  train / evaluate    |            |  accuracy, P/R/F1     |
   |  checkpoint          |            |  confusion matrix     |
   +----------+-----------+            +----------+-----------+
              |                                   |
              +-----------------+-----------------+
                                |
                                v
                     +----------------------+
                     |  visualize.py        |
                     |  curves, matrix,     |
                     |  sample predictions  |
                     +----------------------+
```

### 4.2 Module responsibilities

| Module | Responsibility |
|---|---|
| `fruitclassifier/data.py` | Discover images, split train/val, build DataLoaders |
| `fruitclassifier/transforms.py` | PIL/NumPy augmentation and tensor conversion |
| `fruitclassifier/model.py` | CNN definition and parameter count |
| `fruitclassifier/engine.py` | Seeds, device, train/eval loops, checkpoints |
| `fruitclassifier/metrics.py` | Accuracy, confusion matrix, per-class metrics |
| `fruitclassifier/visualize.py` | SVG curves, confusion matrix, PNG sample grid |
| `train.py` | Training CLI and checkpoint selection |
| `evaluate.py` | Test metrics and report assets |
| `predict.py` | Single-image inference |

### 4.3 Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Load images from class-named folders. |
| FR2 | Create reproducible train/validation/test splits. |
| FR3 | Apply augmentation only during training. |
| FR4 | Train a CNN with cross-entropy loss. |
| FR5 | Save the best checkpoint by validation accuracy. |
| FR6 | Compute accuracy, precision, recall, F1 and confusion matrix. |
| FR7 | Predict a class and probabilities for one image. |
| FR8 | Generate report-ready curves, matrix and sample grid. |

### 4.4 Non-functional requirements

- **Reproducibility:** fixed seed, deterministic split and saved config.
- **Portability:** runs on CPU; CUDA/MPS used automatically if available.
- **Maintainability:** data, model, engine, metrics and visualisation separated.
- **Testability:** 28 unit tests.
- **Dependency-light:** no torchvision; only PyTorch, NumPy and Pillow.

---

## 5. Methodology

### 5.1 Model architecture

```text
Input: (N, 3, 64, 64)
  Conv2d(3 -> 32, 3x3, padding=1) -> BatchNorm2d(32) -> ReLU -> MaxPool2d(2)
  Conv2d(32 -> 64, 3x3, padding=1) -> BatchNorm2d(64) -> ReLU -> MaxPool2d(2)
  Conv2d(64 -> 128, 3x3, padding=1) -> BatchNorm2d(128) -> ReLU -> MaxPool2d(2)
  AdaptiveAvgPool2d((1, 1))
  Flatten
  Dropout(0.35)
  Linear(128 -> 3)
```

Spatial shapes:

| Stage | Output shape |
|---|---|
| Input | 3 x 64 x 64 |
| Conv block 1 + pool | 32 x 32 x 32 |
| Conv block 2 + pool | 64 x 16 x 16 |
| Conv block 3 + pool | 128 x 8 x 8 |
| Adaptive average pool | 128 x 1 x 1 |
| Linear | 3 logits |

Trainable parameters: **94,083**.

### 5.2 Augmentation

Training uses random transformations to reduce over-fitting and improve
invariance:

```text
RandomResizedCrop(64, scale=(0.8, 1.0))
RandomHorizontalFlip(p=0.5)
RandomRotation(±15°)
ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
ToTensor()
Normalize(mean=0.5, std=0.5)
```

Validation and test use resize, tensor conversion and the same normalisation.
No random transform is applied at evaluation time.

### 5.3 Training algorithm

```text
seed everything
load train/val/test datasets
for epoch in 1..max_epochs:
    for each mini-batch:
        forward pass
        cross-entropy loss
        backward pass
        AdamW update
    evaluate on validation set
    scheduler.step(val_accuracy)
    if validation improved:
        save checkpoint
    else if patience exceeded:
        stop
evaluate best checkpoint on test set
```

### 5.4 Hyper-parameters

| Parameter | Value |
|---|---|
| Loss | Cross-entropy |
| Optimiser | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 32 |
| Maximum epochs | 12 |
| Dropout | 0.35 |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 2) |
| Early stopping patience | 4 |
| Image size | 64 x 64 |
| Seed | 42 |

### 5.5 Evaluation metrics

For each class:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 · precision · recall / (precision + recall)
```

Macro F1 is the unweighted mean of the per-class F1 scores. The confusion
matrix counts actual versus predicted classes.

---

## 6. Implementation

### 6.1 Environment

| Item | Value |
|---|---|
| Language | Python 3.10+ |
| Framework | PyTorch |
| Image library | Pillow |
| Numerical library | NumPy |
| Interface | CLI |
| Tests | `unittest` |

The project was executed on CPU in this environment. The code automatically
uses CUDA or MPS if available.

### 6.2 Data pipeline

`FruitDataset` stores a list of `(image_path, label)` pairs. On access it opens
the image, converts it to RGB, applies the transform and returns a tensor and
label. `collect_samples` validates that every class folder exists and contains
images.

`make_datasets` creates the validation split before building transforms, so
the validation images never receive training augmentation.

### 6.3 Reproducibility

`set_seed` seeds Python's `random`, NumPy and PyTorch. The DataLoader uses a
seeded generator. The checkpoint stores the class list and configuration, so
evaluation and prediction reconstruct exactly the same preprocessing.

### 6.4 Checkpointing

The checkpoint contains:

```python
{
    "format_version": 1,
    "classes": ["apple", "banana", "orange"],
    "config": {...},
    "metrics": {...},
    "model_state": model.state_dict(),
}
```

`load_checkpoint` rebuilds the model, loads the weights and switches to
evaluation mode. The saved checkpoint is about 387 KB.

### 6.5 Running the project

```bash
python train.py
python evaluate.py
python predict.py data/fruits/test/banana/100_100.jpg
python -m unittest discover -s tests -v
```

---

## 7. Results and evaluation

### 7.1 Training history

The model trained for 12 epochs. Validation accuracy reached 100% after epoch
1 and stayed there; the best checkpoint was selected at epoch 11 by validation
loss.

| Epoch | Train loss | Train acc | Val loss | Val acc | LR |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.2028 | 0.951 | 0.0762 | 1.000 | 0.00100 |
| 2 | 0.0319 | 1.000 | 0.0109 | 1.000 | 0.00100 |
| 3 | 0.0276 | 0.998 | 0.0055 | 1.000 | 0.00100 |
| 4 | 0.0160 | 0.998 | 0.0028 | 1.000 | 0.00050 |
| 5 | 0.0090 | 1.000 | 0.0025 | 1.000 | 0.00050 |
| 6 | 0.0111 | 0.999 | 0.0022 | 1.000 | 0.00050 |
| 7 | 0.0092 | 0.999 | 0.0015 | 1.000 | 0.00025 |
| 8 | 0.0095 | 0.999 | 0.0020 | 1.000 | 0.00025 |
| 9 | 0.0100 | 0.998 | 0.0014 | 1.000 | 0.00025 |
| 10 | 0.0079 | 0.999 | 0.0010 | 1.000 | 0.00013 |
| 11 | 0.0069 | 1.000 | 0.0009 | 1.000 | 0.00013 |
| 12 | 0.0067 | 0.999 | 0.0009 | 1.000 | 0.00013 |

The loss curves are in `outputs/training_curves.svg`.

### 7.2 Test results

```text
Test images: 490
Accuracy   : 1.0000
Macro F1   : 1.0000

Class        Precision   Recall      F1  Support
apple            1.000    1.000   1.000      164
banana           1.000    1.000   1.000      166
orange           1.000    1.000   1.000      160
```

### 7.3 Confusion matrix

```text
actual \ predicted   apple  banana  orange
apple        164       0       0
banana         0     166       0
orange         0       0     160
```

Every test image was classified correctly. The matrix is available as
`outputs/confusion_matrix.svg` and `outputs/confusion_matrix.txt`.

### 7.4 Sample prediction

```text
Image: data/fruits/test/banana/100_100.jpg
1. banana     99.98%
2. apple      0.01%
3. orange     0.01%
```

A contact sheet of nine test predictions is saved as
`outputs/sample_predictions.png`.

### 7.5 Unit tests

```text
Ran 28 tests in 0.560s

OK
```

The tests cover transforms, dataset discovery and splits, model shapes,
metrics, checkpoints, train/evaluate loops and visualisation assets.

---

## 8. Discussion

### 8.1 Why the accuracy is so high

Fruits-360 images were captured in a controlled setup: one fruit, a mostly
white background, consistent lighting and a fixed camera. Under these
conditions, colour and shape are highly discriminative, and even a small CNN
can separate apple, banana and orange almost perfectly.

### 8.2 What the result does and does not show

It shows that the pipeline is correct and that the model can fit this dataset.
It does **not** show that the model would work on a phone photo of a fruit on a
table, in a basket, partially occluded, or under poor lighting. The test set
comes from the same controlled distribution as training.

### 8.3 Why macro F1 is reported

Accuracy can hide poor performance on a minority class. Macro F1 averages the
per-class F1 scores, giving each class equal weight. Here both metrics are 1.0,
but the habit matters for imbalanced datasets.

### 8.4 Reproducibility

The split, augmentation randomness and model initialisation are seeded. The
checkpoint stores the class order and preprocessing configuration, so a
prediction can be reproduced from the saved file.

---

## 9. Limitations and future work

### 9.1 Limitations

1. **Only three classes** and one apple variety.
2. **Studio images** with clean backgrounds.
3. **No object detection** - exactly one fruit is assumed.
4. **Small model** - no transfer learning or architecture search.
5. **No calibration analysis** - probabilities are not checked for reliability.
6. **No deployment** - only CLI inference.
7. **CPU training** in this environment; larger data would need a GPU.

### 9.2 Future work

- Add more fruit classes and real-world photographs.
- Use transfer learning with MobileNet, ResNet or EfficientNet.
- Add Grad-CAM to explain predictions.
- Export the model to ONNX or TorchScript.
- Build a small web or mobile demo.
- Run a hyper-parameter search.
- Evaluate on a separate, independently collected test set.

---

## 10. Conclusion

This project implemented a complete CNN image-classification pipeline for
three fruit classes using PyTorch. It covered data discovery, reproducible
splitting, PIL-based augmentation, CNN design, training with validation-based
checkpointing, and a full evaluation with per-class metrics and a confusion
matrix. The model achieved 100% test accuracy and macro F1 on the held-out
Fruits-360 subset with 94,083 parameters.

The perfect score reflects the clean, controlled nature of the dataset rather
than solved real-world fruit recognition. Still, the project demonstrates the
complete deep-learning workflow and provides a solid base for transfer
learning, explainability and deployment.

---

## 11. References

1. LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. "Gradient-based learning
   applied to document recognition." *Proceedings of the IEEE*, 86(11),
   2278-2324, 1998.
2. Krizhevsky, A., Sutskever, I. and Hinton, G. E. "ImageNet classification with
   deep convolutional neural networks." *NeurIPS*, 2012.
3. He, K., Zhang, X., Ren, S. and Sun, J. "Deep residual learning for image
   recognition." *CVPR*, 2016.
4. Ioffe, S. and Szegedy, C. "Batch normalization: accelerating deep network
   training by reducing internal covariate shift." *ICML*, 2015.
5. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov,
   R. "Dropout: a simple way to prevent neural networks from overfitting."
   *JMLR*, 15(1), 1929-1958, 2014.
6. Loshchilov, I. and Hutter, F. "Decoupled weight decay regularization."
   *ICLR*, 2019.
7. Mureșan, H. and Oltean, M. "Fruit recognition from images using deep
   learning." *Acta Universitatis Sapientiae, Informatica*, 10(1), 26-42, 2018.
8. Paszke, A. et al. "PyTorch: an imperative style, high-performance deep
   learning library." *NeurIPS*, 2019.

---

## Appendix A - How to run

```bash
cd fruit-image-classifier

# Optional virtual environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train
python train.py

# Evaluate
python evaluate.py

# Predict
python predict.py data/fruits/test/banana/100_100.jpg

# Tests
python -m unittest discover -s tests -v
```

---

## Appendix B - Report checklist

- [ ] Replace the title-page placeholders.
- [ ] Add your college logo if required.
- [ ] Export this Markdown to PDF or Word using your college template.
- [ ] Attach `outputs/training_curves.svg` and
      `outputs/confusion_matrix.svg`.
- [ ] Attach `outputs/sample_predictions.png`.
- [ ] Include the terminal output of `train.py` and `evaluate.py`.
- [ ] Read `docs/VIVA_QUESTIONS.md` before the presentation.
