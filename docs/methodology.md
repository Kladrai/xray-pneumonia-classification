# Methodology

Notebook: `notebooks/pneumonia_classification.ipynb`

## Task

Binary classification of chest X-rays: `NORMAL` (label 0) or `PNEUMONIA` (label 1). Pneumonia is treated as the positive class when computing precision and recall.

## Data

Kaggle Chest X-Ray Images (Pneumonia), see [data/README.md](../data/README.md).

- Train: 5216 images (1341 normal, 3875 pneumonia)
- Validation: 16 images
- Test: 624 images (234 normal, 390 pneumonia)

Two things to keep in mind:

- The training set is imbalanced, about 3 pneumonia images for every normal one. No class weights or resampling are used.
- The validation set is tiny, so validation curves are noisy and should not be over-read. The test set is the better comparison.

![normal vs pneumonia](../results/normal_vs_pneumonia.png)

## Preprocessing

| Models | Image size | Preprocessing |
|---|---|---|
| Run 1, run 2 (custom CNN) | 150 x 150 | rescale to [0, 1] |
| Run 3, run 4 (VGG16) | 224 x 224 | VGG16 `preprocess_input` |

The X-rays are grayscale but are loaded as 3-channel images, since VGG16 expects 3 channels.

## Augmentation

Training images only (validation and test images are not augmented):

- rotation up to 20 degrees
- width and height shift up to 20%
- shear up to 20%
- zoom up to 20%
- horizontal flip

## Models

**Custom CNN (runs 1 and 2)**

Three blocks of `Conv2D(3x3) + MaxPooling(2x2)` with 32, 64 and 128 filters, then `Flatten`, `Dense(512)` and a sigmoid output. About 19 million parameters, most of them in the dense layer. Run 2 adds dropout: 0.2 after the second and third block and 0.5 after the dense layer.

**VGG16 (runs 3 and 4)**

VGG16 pretrained on ImageNet without its top layers, followed by `Flatten`, `Dense(512)`, `Dropout(0.5)` and a sigmoid output.

- Run 3: the VGG16 base is frozen, only the new classifier head is trained.
- Run 4: layers from `block4_conv1` onwards are unfrozen and trained together with the head, with a very low learning rate (1e-5).

## Training

| Run | Optimizer | Epochs |
|---|---|---|
| 1 | Adam (default) | 50 |
| 2 | Adam (default) | 50 |
| 3 | Adam (default) | 20 |
| 4 | Adam, lr 1e-5 | 10 more (continues from run 3, so 30 in total) |

Loss: binary cross-entropy. Batch size: 32. The random seed is fixed at 42, but results can still change a bit between machines.

## Evaluation

All models are evaluated on the 624 test images. The test generator is not shuffled so predictions line up with the true labels. A prediction above 0.5 is counted as pneumonia.

Metrics saved for each run:

- test accuracy and loss
- confusion matrix
- precision, recall (sensitivity), specificity and F1 for the pneumonia class

For a screening task like this, recall matters a lot because a missed pneumonia case (false negative) is worse than a false alarm. Specificity shows how many healthy patients get flagged.

## Outputs

Each run writes its files to `experiments/runX/`, see [experiments.md](experiments.md). Copies of the confusion matrices and performance plots are collected in `results/`, and run 4 is used for the sample predictions.
