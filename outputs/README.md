# Generated outputs

These files are produced by the scripts:

| File | Created by | Purpose |
|---|---|---|
| `fruit_cnn.pt` | `train.py` | Best checkpoint (weights, classes and config) |
| `training_history.json` | `train.py` | Loss/accuracy for every epoch |
| `training_curves.svg` | `train.py` | Loss and accuracy curves |
| `metrics.json` | `evaluate.py` | Test accuracy, macro F1, per-class metrics |
| `confusion_matrix.txt` | `evaluate.py` | Plain-text confusion matrix |
| `confusion_matrix.svg` | `evaluate.py` | Coloured confusion matrix |
| `sample_predictions.png` | `evaluate.py` | Nine test images with predictions |

The included checkpoint was trained with seed 42 on CPU.
