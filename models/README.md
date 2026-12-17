# Models

| File | Description |
|---|---|
| `baseline_model.keras` | Run 1 baseline CNN (3 conv blocks + dense layer, 150 x 150 input) |

The notebook saves this file when it reaches the end of run 1.

The models of all four runs are saved in `experiments/runX/model.keras`.

## Loading a model

```python
import tensorflow as tf

model = tf.keras.models.load_model('models/baseline_model.keras')
```

Input preprocessing depends on the model:

| Model | Input size | Preprocessing |
|---|---|---|
| Run 1, run 2 | 150 x 150 | pixels divided by 255 |
| Run 3, run 4 | 224 x 224 | `tensorflow.keras.applications.vgg16.preprocess_input` |

The output is one sigmoid value. Above 0.5 means PNEUMONIA, otherwise NORMAL.

## Git

The `.keras` files are ignored by git. The baseline is about 70 MB and the VGG16 models are larger than GitHub's 100 MB file limit. Use Git LFS or a GitHub release if you want to share them.
