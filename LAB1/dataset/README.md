# Fashion MNIST Dataset

## Overview
Fashion-MNIST is a dataset of Zalando's article images—consisting of a training set of 60,000 examples and a test set of 10,000 examples. Each example is a 28x28 grayscale image, associated with a label from 10 classes.

- **Total Samples:** 70,000 (60,000 Train, 10,000 Test)
- **Image Resolution:** 28 × 28 pixels (784 grayscale features per image)
- **Pixel Value Range:** 0 to 255 (Normalized to [0.0, 1.0] in model preprocessing)
- **Number of Classes:** 10

## Class Label Mapping
| Class ID | Class Name | Description |
|:---:|:---|:---|
| 0 | T-shirt/top | Short-sleeved shirts, tops, tees |
| 1 | Trouser | Pants, jeans, trousers |
| 2 | Pullover | Sweaters, hoodies, jumpers |
| 3 | Dress | Dresses and frocks |
| 4 | Coat | Winter coats, jackets, outerwear |
| 5 | Sandal | Open-toed sandals, flats |
| 6 | Shirt | Formal/casual collared button-down shirts |
| 7 | Sneaker | Athletic shoes, sneakers, trainers |
| 8 | Bag | Handbags, backpacks, totes |
| 9 | Ankle boot | High boots, ankle boots, winter boots |

## Files in this Directory
- `fashion_mnist_sample.csv`: Tabular sample with 784 pixel columns (`pixel1` to `pixel784`) and the class `label`.
- `README.md`: Dataset documentation and loading instructions.

## Loading in Python

### Method 1: Using TensorFlow / Keras (Recommended)
```python
from tensorflow.keras.datasets import fashion_mnist

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Normalization
X_train = X_train / 255.0
X_test = X_test / 255.0

print(f"X_train shape: {X_train.shape}")  # (60000, 28, 28)
print(f"y_train shape: {y_train.shape}")  # (60000,)
print(f"X_test shape:  {X_test.shape}")   # (10000, 28, 28)
```

### Method 2: Using the Local CSV Sample
```python
import pandas as pd
import numpy as np

df = pd.read_csv("dataset/fashion_mnist_sample.csv")
labels = df["label"].values
images = df.drop(columns=["label"]).values.reshape(-1, 28, 28) / 255.0

print(f"Loaded {images.shape[0]} sample images of shape {images.shape[1:]}")
```
