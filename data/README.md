# Fruit dataset

This folder contains a **three-class subset** of the
[Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset) dataset.

## Classes

| Folder | Fruits-360 class | Train images | Test images |
|---|---|---:|---:|
| `apple` | Apple Red 1 | 492 | 164 |
| `banana` | Banana | 490 | 166 |
| `orange` | Orange | 479 | 160 |
| **Total** | | **1,461** | **490** |

The training images are split again by the code:

- 85% training (`1,242` images)
- 15% validation (`219` images)

The test folder is never used for model selection.

## Image properties

- RGB, 100 x 100 pixels
- One fruit per image
- Mostly white studio background
- Images are resized to 64 x 64 by the training pipeline

## Source and license

The subset comes from **Fruits-360**, created by Horea Mureșan and Mihai
Oltean. The upstream repository is released under the MIT license; see
[`LICENSE_FRUITS360`](LICENSE_FRUITS360).

If you use this dataset, cite:

> Horea Mureșan and Mihai Oltean. "Fruit recognition from images using deep
> learning." *Acta Universitatis Sapientiae, Informatica*, 10(1), 26-42, 2018.

The subset is included for an educational, non-commercial project.
