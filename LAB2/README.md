# Lab 2: Multilayer Perceptron (MLP) for Iris Classification

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Design and implement a Multilayer Perceptron (MLP) for classification of the Iris dataset using TensorFlow/Keras. Perform feature standardization, stratified train-test splitting, train the network with backpropagation, and evaluate its multi-class performance using Accuracy, Loss curves, and a Confusion Matrix.

---

## 🎯 Objectives
1. Understand the architecture of a Feed-Forward Multilayer Perceptron (MLP) with multiple hidden layers.
2. Standardize continuous numerical features using Z-score standardization ($z = \frac{x - \mu}{\sigma}$).
3. Implement stratified data splitting to preserve class proportions across training and testing partitions.
4. Construct a Sequential neural network with non-linear activation functions (ReLU) and multi-class probability outputs (Softmax).
5. Quantify classification performance using categorical metrics: Confusion Matrix, Classification Report, Accuracy, and Loss.

---

## 📂 Folder Structure
```
LAB2/
├── dataset/
│   ├── iris.csv             # Full 150-sample Iris dataset
│   └── README.md            # Dataset schema & loader code
├── DL_LAB2.docx             # VIT Pune practical report sheet
├── MLP_Iris.ipynb           # Executed Jupyter Notebook
└── README.md                # Comprehensive lab documentation
```

---

## 🏗️ Model Architecture

```
Input Features (4 dimensions: sepal_len, sepal_wid, petal_len, petal_wid)
                               │
                               ▼
        [Hidden Layer 1: 16 Neurons, ReLU Activation]
                               │
                               ▼
        [Hidden Layer 2: 8 Neurons, ReLU Activation]
                               │
                               ▼
       [Output Layer: 3 Neurons, Softmax Activation]
                               │
                               ▼
     Predicted Class Probabilities: [Setosa, Versicolor, Virginica]
```

### Mathematical Formulation
1. **Z-Score Feature Standardization:**
   $$x' = \frac{x - \mu}{\sigma}$$
2. **Hidden Layer 1:**
   $$a^{[1]} = \text{ReLU}\left(W^{[1]} x' + b^{[1]}\right) = \max\left(0, W^{[1]} x' + b^{[1]}\right)$$
   Where $W^{[1]} \in \mathbb{R}^{16 \times 4}$ and $b^{[1]} \in \mathbb{R}^{16}$.
3. **Hidden Layer 2:**
   $$a^{[2]} = \text{ReLU}\left(W^{[2]} a^{[1]} + b^{[2]}\right)$$
   Where $W^{[2]} \in \mathbb{R}^{8 \times 16}$ and $b^{[2]} \in \mathbb{R}^{8}$.
4. **Output Layer (Softmax):**
   $$\hat{y}_k = \frac{e^{z_k^{[3]}}}{\sum_{j=1}^{3} e^{z_j^{[3]}}}, \quad k \in \{0, 1, 2\}$$
5. **Loss Function (Sparse Categorical Cross-Entropy):**
   $$\mathcal{L}_{CE} = -\sum_{k=0}^{2} y_k \log(\hat{y}_k)$$

---

## 📊 Dataset Overview
The dataset consists of 150 samples evenly distributed among 3 classes:
- **Setosa ($y=0$):** 50 samples
- **Versicolor ($y=1$):** 50 samples
- **Virginica ($y=2$):** 50 samples

Train-Test Split: **80% Training (120 samples)** and **20% Testing (30 samples)** using `stratify=y` to ensure exactly 10 samples per class in the test set.

---

## ⚙️ Step-by-Step Algorithm
1. **Load Data:** Import dataset using `pd.read_csv("dataset/iris.csv")` or `sklearn.datasets.load_iris()`.
2. **Stratified Split:** Split into 80% train and 20% test using `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.
3. **Standardization:** Fit `StandardScaler` on `X_train` and transform both `X_train` and `X_test`.
4. **Architecture Construction:**
   - Input layer dimension: 4
   - Dense layer 1: 16 units, activation `'relu'`
   - Dense layer 2: 8 units, activation `'relu'`
   - Output layer: 3 units, activation `'softmax'`
5. **Compilation:**
   - Optimizer: `Adam(learning_rate=0.01)`
   - Loss: `sparse_categorical_crossentropy`
   - Metrics: `['accuracy']`
6. **Training:** Fit the network for 50–100 epochs with `batch_size=16`.
7. **Evaluation:** Compute predicted labels via `np.argmax(model.predict(X_test), axis=1)`, generate confusion matrix, accuracy score, and precision-recall report.

---

## 💻 Python Implementation

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load Data
iris = load_iris()
X, y = iris.data, iris.target

# 2. Stratified Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Feature Standardization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Construct Multilayer Perceptron
model = Sequential([
    Dense(16, activation='relu', input_shape=(4,), name="hidden_1"),
    Dense(8, activation='relu', name="hidden_2"),
    Dense(3, activation='softmax', name="output_probabilities")
])

# 5. Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Train
history = model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=0
)

# 7. Evaluate
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))
```

---

## 📈 Results & Key Observations
- **Test Set Accuracy:** **$96.67\% - 100\%$** (Typically 29/30 or 30/30 correct classifications).
- **Confusion Matrix:**
  $$\begin{bmatrix} 10 & 0 & 0 \\ 0 & 10 & 0 \\ 0 & 1 & 9 \end{bmatrix}$$
- **Observations:**
  - *Iris setosa* is linearly separable and achieves 100% precision and recall immediately.
  - *Versicolor* and *Virginica* share feature overlap in petal length/width; the non-linear boundaries formed by the 2 hidden layers with ReLU resolve this overlap effectively.
  - Feature scaling is critical: without standardization, features with larger numeric variance dominate gradient updates, slowing down convergence.

---

## 🚀 How to Run
```bash
cd LAB2
jupyter notebook "MLP_Iris.ipynb"
```
Or run directly inside Google Colab or VS Code.
