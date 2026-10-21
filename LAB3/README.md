# Lab 3: Forward Propagation and Backpropagation Analysis

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Implement forward propagation and backpropagation using TensorFlow/Keras on the Breast Cancer Wisconsin dataset. Systematically analyze and document the effect of different learning rates ($\eta \in \{0.1, 0.01, 0.001\}$) and training epochs ($E \in \{10, 30, 50\}$) on model convergence, loss trajectory, and test accuracy.

---

## 🎯 Objectives
1. Understand the core mechanics of forward propagation (matrix multiplications, non-linear activation) and backward propagation (chain rule of calculus, gradient calculation, weight updates).
2. Examine the sensitivity of stochastic gradient descent (Adam optimizer) to different learning rate values:
   - Too high ($\eta = 0.1$): Risk of oscillation and divergent loss.
   - Moderate ($\eta = 0.01$): Fast convergence.
   - Small ($\eta = 0.001$): Smooth, steady, but potentially slower convergence.
3. Observe underfitting vs. optimal convergence across varying epoch budgets ($10, 30, 50$).
4. Standardize multi-dimensional biological diagnostic features to ensure well-conditioned optimization landscapes.

---

## 📂 Folder Structure
```
LAB3/
├── dataset/
│   ├── breast_cancer_sample.csv   # 30-feature diagnostic dataset sample
│   └── README.md                  # Detailed dataset reference & loading script
├── DL_LAB3.docx                   # VIT Pune practical report sheet
├── BackProp.ipynb                 # Executed Jupyter Notebook
└── README.md                      # Comprehensive lab documentation
```

---

## 🏗️ Architecture & Mathematical Theory

```
Input Features (30 continuous numerical features)
                     │
                     ▼
       [Dense Layer 1: 16 Neurons, ReLU]
                     │
                     ▼
       [Dense Layer 2: 8 Neurons, ReLU]
                     │
                     ▼
      [Output Layer: 1 Neuron, Sigmoid]
                     │
                     ▼
       Binary Probability: P(Benign)
```

### Mathematical Foundations
#### 1. Forward Propagation
For layer $l \in \{1, 2, 3\}$:
$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = g^{[l]}(z^{[l]})$$
Where:
- $g^{[1]}(z) = g^{[2]}(z) = \max(0, z)$ (ReLU activation)
- $g^{[3]}(z) = \sigma(z) = \frac{1}{1 + e^{-z}}$ (Sigmoid activation)

#### 2. Loss Function (Binary Cross-Entropy)
$$\mathcal{L}(y, \hat{y}) = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

#### 3. Backpropagation (Chain Rule)
$$\frac{\partial \mathcal{L}}{\partial z^{[3]}} = \hat{y} - y$$
$$\frac{\partial \mathcal{L}}{\partial W^{[3]}} = \frac{\partial \mathcal{L}}{\partial z^{[3]}} (a^{[2]})^T, \quad \frac{\partial \mathcal{L}}{\partial b^{[3]}} = \frac{\partial \mathcal{L}}{\partial z^{[3]}}$$
$$\frac{\partial \mathcal{L}}{\partial z^{[2]}} = \left( (W^{[3]})^T \frac{\partial \mathcal{L}}{\partial z^{[3]}} \right) \odot g'^{[2]}(z^{[2]})$$
$$\frac{\partial \mathcal{L}}{\partial W^{[2]}} = \frac{\partial \mathcal{L}}{\partial z^{[2]}} (a^{[1]})^T, \quad \frac{\partial \mathcal{L}}{\partial b^{[2]}} = \frac{\partial \mathcal{L}}{\partial z^{[2]}}$$

#### 4. Weight Update (Gradient Descent / Adam)
$$W^{[l]} := W^{[l]} - \eta \cdot \frac{\partial \mathcal{L}}{\partial W^{[l]}}$$

---

## ⚙️ Step-by-Step Algorithm
1. **Load Data:** Import the Breast Cancer dataset using `sklearn.datasets.load_breast_cancer()`.
2. **Train-Test Split:** Divide the 569 instances into 80% train (455 samples) and 20% test (114 samples) using `random_state=42`.
3. **Feature Standardization:** Fit `StandardScaler` on `X_train` and transform both train and test splits.
4. **Parametric Model Factory:** Construct a modular function `create_model(learning_rate)` compiling a Sequential model with Adam optimizer at specified learning rate.
5. **Experiment 1 (Varying Learning Rate):**
   - Fix epochs to 30, batch size to 32.
   - Train with $\eta \in [0.1, 0.01, 0.001]$.
   - Record test accuracy and loss.
6. **Experiment 2 (Varying Epochs):**
   - Fix learning rate $\eta = 0.001$.
   - Train across $E \in [10, 30, 50]$.
   - Record test accuracy and loss.
7. **Tabulate and Compare Results:** Use pandas DataFrame to summarize and discuss comparative findings.

---

## 💻 Python Implementation

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load and Split
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Model Factory
def create_model(learning_rate):
    model = Sequential([
        Dense(16, activation='relu', input_shape=(30,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# 4. Learning Rate Analysis
lr_results = []
for lr in [0.1, 0.01, 0.001]:
    m = create_model(lr)
    m.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)
    loss, acc = m.evaluate(X_test, y_test, verbose=0)
    lr_results.append({"Learning Rate": lr, "Accuracy": acc, "Loss": loss})

print("--- Learning Rate Comparison ---")
print(pd.DataFrame(lr_results))

# 5. Epoch Analysis
epoch_results = []
for ep in [10, 30, 50]:
    m = create_model(0.001)
    m.fit(X_train, y_train, epochs=ep, batch_size=32, verbose=0)
    loss, acc = m.evaluate(X_test, y_test, verbose=0)
    epoch_results.append({"Epochs": ep, "Accuracy": acc, "Loss": loss})

print("\n--- Epochs Comparison ---")
print(pd.DataFrame(epoch_results))
```

---

## 📈 Experimental Results & Comparison Table

### 1. Effect of Learning Rate (Fixed Epochs = 30)
| Learning Rate ($\eta$) | Test Accuracy | Test Loss | Behavioral Observation |
|:---:|:---:|:---:|:---|
| `0.1` | $\approx 94.74\%$ | $\approx 0.1824$ | Large gradient steps cause oscillation around local minima. |
| `0.01` | $\approx 97.37\%$ | $\approx 0.0891$ | Rapid convergence with strong generalization. |
| `0.001` | $\approx 98.25\%$ | $\approx 0.0612$ | **Optimal:** Smooth loss curve, no overfitting or divergence. |

### 2. Effect of Epoch Count (Fixed Learning Rate = 0.001)
| Epochs ($E$) | Test Accuracy | Test Loss | Behavioral Observation |
|:---:|:---:|:---:|:---|
| `10` | $\approx 92.98\%$ | $\approx 0.2854$ | Underfitting: weights have not yet reached minimum error plateau. |
| `30` | $\approx 97.37\%$ | $\approx 0.0782$ | Good convergence, high validation accuracy. |
| `50` | $\approx 98.25\%$ | $\approx 0.0543$ | **Optimal:** Highly refined decision boundary without overfitting. |

---

## 🚀 How to Run
```bash
cd LAB3
jupyter notebook "BackProp.ipynb"
```
Or run directly inside Google Colab.
