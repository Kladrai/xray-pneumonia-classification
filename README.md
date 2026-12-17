# Chest X-Ray Pneumonia Classification

Classifying chest X-rays as NORMAL or PNEUMONIA with TensorFlow / Keras. Four runs are compared: a baseline CNN, the same CNN with dropout, VGG16 transfer learning and VGG16 fine-tuning.

![normal vs pneumonia](results/normal_vs_pneumonia.png)

## Results

Test set (624 images), pneumonia is the positive class. Numbers are from my original runs, see docs/experiments.md.

| Run | Model | Accuracy | Precision | Recall | Specificity | F1 |
|-----|-------|----------|-----------|--------|-------------|-----|
| 1 | Baseline CNN | 0.8782 | 0.8601 | 0.9615 | 0.7393 | 0.9080 |
| 2 | CNN + dropout | 0.8766 | 0.8864 | 0.9205 | 0.8034 | 0.9031 |
| 3 | VGG16 (frozen) | 0.9215 | 0.9108 | 0.9692 | 0.8419 | 0.9391 |
| 4 | VGG16 (fine-tuned) | 0.9263 | 0.9155 | 0.9718 | 0.8504 | 0.9428 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the dataset from Kaggle and place it in `data/chest_xray/`, see [data/README.md](data/README.md).
2. Open `notebooks/pneumonia_classification.ipynb` and run it from inside the `notebooks/` folder.

Training all four runs takes a long time on CPU (50 + 50 + 20 + 10 epochs), a GPU helps a lot.

## Project structure

```
notebooks/     the notebook
data/          dataset (not tracked)
models/        baseline model
experiments/   one folder per run: model, plots, confusion matrix, summary
results/       confusion matrices, performance plots and sample predictions of all runs
docs/          methodology and experiment notes
```

## Docs

- [Methodology](docs/methodology.md) - data, preprocessing, models, training, evaluation
- [Experiments](docs/experiments.md) - what changed in each run and how it did

## Disclaimer

This is a learning project. It is not a medical device and should not be used for diagnosis.
