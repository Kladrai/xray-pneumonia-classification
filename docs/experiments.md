# Experiments

Four runs, each one changing one thing from the previous one. All numbers are on the 624 test images.

The values below come from my original training runs. If you rerun the notebook the numbers will be slightly different, the exact ones are in `experiments/runX/results_summary.txt`.

| Run | Change | Test accuracy | Test loss | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| 1 | Baseline CNN | 0.8670 | 0.4395 | 0.8330 | 0.9846 | 0.6709 | 0.9025 |
| 2 | + dropout | 0.8990 | 0.2534 | 0.8811 | 0.9692 | 0.7821 | 0.9231 |
| 3 | VGG16, frozen base | 0.9135 | 0.3635 | 0.8853 | 0.9897 | 0.7863 | 0.9346 |
| 4 | VGG16, fine-tuned | 0.9311 | 0.2917 | 0.9161 | 0.9795 | 0.8504 | 0.9467 |

Precision, recall, specificity and F1 are calculated for the pneumonia class from the confusion matrices.

Each run folder in `experiments/` has:

- `model.keras` - the trained model
- `performance_plots.png` - accuracy and loss curves
- `confusion_matrix.png` - test set confusion matrix
- `combined_summary.png` - curves, confusion matrix and metrics in one picture
- `results_summary.txt` - metrics, classification report and model summary

## Run 1 - Baseline CNN

Small CNN trained from scratch for 50 epochs.

| | NORMAL (pred) | PNEUMONIA (pred) |
|---|---|---|
| **NORMAL (true)** | 157 | 77 |
| **PNEUMONIA (true)** | 6 | 384 |

It finds almost all pneumonia cases (6 missed) but flags 77 of the 234 healthy images as pneumonia. Training accuracy reached about 96% by the end, while validation accuracy ended at 75% on the tiny validation set, which hints at overfitting.

![run 1](../results/performance_plots/run1_performance_plots.png)

## Run 2 - Dropout

Same CNN with dropout layers added.

| | NORMAL (pred) | PNEUMONIA (pred) |
|---|---|---|
| **NORMAL (true)** | 183 | 51 |
| **PNEUMONIA (true)** | 12 | 378 |

Test accuracy goes up by about 3 points and test loss drops from 0.44 to 0.25. False alarms fall from 77 to 51, at the cost of 6 more missed pneumonia cases.

![run 2](../results/performance_plots/run2_performance_plots.png)

## Run 3 - VGG16 transfer learning

Pretrained VGG16 base frozen, only the new classifier is trained for 20 epochs.

| | NORMAL (pred) | PNEUMONIA (pred) |
|---|---|---|
| **NORMAL (true)** | 184 | 50 |
| **PNEUMONIA (true)** | 4 | 386 |

Highest recall of all runs (only 4 missed cases), but the number of false alarms is about the same as run 2. Test loss is higher than run 2 even though accuracy is better, which can happen when a model is very confident on the images it gets wrong.

![run 3](../results/performance_plots/run3_performance_plots.png)

## Run 4 - VGG16 fine-tuning

The last VGG16 blocks (from `block4_conv1`) are unfrozen and trained for 10 more epochs with learning rate 1e-5.

| | NORMAL (pred) | PNEUMONIA (pred) |
|---|---|---|
| **NORMAL (true)** | 199 | 35 |
| **PNEUMONIA (true)** | 8 | 382 |

Best accuracy, precision and specificity. False alarms drop to 35 and only 8 pneumonia cases are missed. The vertical red line in the plot marks where fine-tuning starts.

![run 4](../results/performance_plots/run4_performance_plots.png)

## Sample predictions

Predictions of the run 4 model on test images, green titles are correct and red titles are wrong.

![random predictions](../results/sample_predictions/random_predictions.png)
![misclassified](../results/sample_predictions/misclassified.png)

## Notes

- The validation set has only 16 images, so the validation curves jump between a few fixed values (for example 1.0 accuracy in run 4). Use the test numbers to compare runs.
- Each result comes from a single training run, so differences of one or two points between runs could partly be noise.
- The test set is also used for the final comparison, there is no separate hold-out set.
