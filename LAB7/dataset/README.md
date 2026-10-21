# CIFAR-10 Image Classification Dataset

## Overview
The CIFAR-10 dataset (Canadian Institute For Advanced Research) is an established computer vision benchmark consisting of 60,000 $32 \times 32$ color images distributed equally across 10 mutually exclusive classes.

- **Total Images:** 60,000 RGB images
- **Train Split:** 50,000 images (5,000 per class)
- **Test Split:** 10,000 images (1,000 per class)
- **Resolution:** $32 \times 32 \times 3$ (Red, Green, Blue channels)
- **Classes:** 10 categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)

## Class Definitions
| Class ID | Class Name | Category Type | Sample Count (Train/Test) |
|:---:|:---|:---|:---:|
| `0` | `airplane` | Vehicle | 5,000 / 1,000 |
| `1` | `automobile`| Vehicle | 5,000 / 1,000 |
| `2` | `bird` | Animal | 5,000 / 1,000 |
| `3` | `cat` | Animal | 5,000 / 1,000 |
| `4` | `deer` | Animal | 5,000 / 1,000 |
| `5` | `dog` | Animal | 5,000 / 1,000 |
| `6` | `frog` | Animal | 5,000 / 1,000 |
| `7` | `horse` | Animal | 5,000 / 1,000 |
| `8` | `ship` | Vehicle | 5,000 / 1,000 |
| `9` | `truck` | Vehicle | 5,000 / 1,000 |

## Files in this Directory
- `cifar10_classes.csv`: Tabular metadata listing all 10 classes, categories, and sample splits.
- `README.md`: Dataset overview and loading instructions.

## Loading in Python via TensorFlow / Keras
```python
from tensorflow.keras.datasets import cifar10

(X_train, y_train), (X_test, y_test) = cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")  # (50000, 32, 32, 3)
print(f"X_test:  {X_test.shape},  y_test:  {y_test.shape}")   # (10000, 32, 32, 3)
```
