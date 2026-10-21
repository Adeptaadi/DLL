# Breast Cancer Wisconsin (Diagnostic) Dataset

## Overview
The Breast Cancer Wisconsin (Diagnostic) Dataset is a benchmark binary classification dataset computed from digitized images of a fine needle aspirate (FNA) of a breast mass. The features describe characteristics of the cell nuclei present in the image.

- **Total Instances:** 569 samples
  - Malignant (`0`): 212 samples (37.3%)
  - Benign (`1`): 357 samples (62.7%)
- **Feature Count:** 30 continuous real-valued numeric attributes
- **Target Variable:** Binary classification (`0` = Malignant, `1` = Benign)

## Feature Groups (10 Base Measures × 3 Aggregations)
For each cell nucleus, 10 base characteristics are computed:
1. `radius` (mean of distances from center to points on perimeter)
2. `texture` (standard deviation of gray-scale values)
3. `perimeter`
4. `area`
5. `smoothness` (local variation in radius lengths)
6. `compactness` (perimeter^2 / area - 1.0)
7. `concavity` (severity of concave portions of the contour)
8. `concave points` (number of concave portions of the contour)
9. `symmetry`
10. `fractal dimension` ("coastline approximation" - 1)

These 10 measures are recorded in three sets:
- **Mean:** `mean_radius`, `mean_texture`, ..., `mean_fractal_dimension`
- **Standard Error:** `radius_error`, `texture_error`, ..., `fractal_dimension_error`
- **Worst / Largest:** `worst_radius`, `worst_texture`, ..., `worst_fractal_dimension`

## Files in this Directory
- `breast_cancer_sample.csv`: Sample CSV dataset with all 30 features and target labels.
- `README.md`: Dataset documentation and loading code.

## Loading the Dataset in Python

### Method 1: Using Scikit-Learn (Full 569 Samples)
```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X = data.data      # Shape: (569, 30)
y = data.target    # Shape: (569,)
feature_names = data.feature_names
target_names = data.target_names  # ['malignant', 'benign']
```

### Method 2: Using the Local CSV File
```python
import pandas as pd

df = pd.read_csv("dataset/breast_cancer_sample.csv")
X = df.drop(columns=["target"]).values
y = df["target"].values

print(f"Features shape: {X.shape}, Target shape: {y.shape}")
```
