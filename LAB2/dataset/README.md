# Iris Flower Dataset

## Overview
The Iris dataset is a classic multivariate dataset introduced by British statistician and biologist Ronald Fisher in 1936. It consists of 50 samples from each of three species of *Iris* flowers (*Iris setosa*, *Iris virginica*, and *Iris versicolor*). Four features were measured from each sample: the length and the width of the sepals and petals, in centimeters.

- **Total Samples:** 150 instances (balanced: 50 per class)
- **Number of Features:** 4 continuous numerical attributes
- **Target Variable:** 3 classes (`setosa`, `versicolor`, `virginica`)

## Feature Schema
| Column Name | Data Type | Units | Description |
|:---|:---:|:---:|:---|
| `sepal_length` | Float | cm | Length of the outer flower sepals |
| `sepal_width` | Float | cm | Width of the outer flower sepals |
| `petal_length` | Float | cm | Length of the inner flower petals |
| `petal_width` | Float | cm | Width of the inner flower petals |
| `species` | String | - | Class name (`setosa`, `versicolor`, `virginica`) |
| `target` | Integer | - | Encoded target class (`0`, `1`, `2`) |

## Class Labels
- `0`: **Iris setosa** (linearly separable from the other two)
- `1`: **Iris versicolor** (partially overlapping with virginica)
- `2`: **Iris virginica**

## Loading the Dataset in Python

### Method 1: Using the Local CSV File
```python
import pandas as pd

df = pd.read_csv("dataset/iris.csv")
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]].values
y = df["target"].values

print(f"Features shape: {X.shape}, Target shape: {y.shape}")
```

### Method 2: Using Scikit-Learn
```python
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names
```
