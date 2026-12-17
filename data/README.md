# Data

The notebook uses the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle (Paul Mooney):
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The images are pediatric chest X-rays, labelled `NORMAL` or `PNEUMONIA`.

## Setup

Download the dataset and unzip it here so the folder looks like this:

```
data/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

The Kaggle zip sometimes contains a second `chest_xray` folder inside the first one (and a `__MACOSX` folder). If that happens, move the inner `chest_xray` up so the paths above are correct.

## Split sizes

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1341 | 3875 | 5216 |
| val | - | - | 16 |
| test | 234 | 390 | 624 |

The validation set is very small (16 images), so validation accuracy jumps a lot between epochs.

The dataset itself is not stored in the repo (see `.gitignore`).
