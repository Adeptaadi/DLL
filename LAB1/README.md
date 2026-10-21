# Lab 1: TensorFlow & Keras Setup, Preprocessing, and Fashion-MNIST Classification

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Install and configure TensorFlow/Keras in Google Colab/Local Python environment. Perform data loading, exploration, preprocessing, normalization, train-test splitting, data visualization, and build an end-to-end classification pipeline on the **Fashion-MNIST** dataset.

---

## 🎯 Objectives
1. Configure a reproducible Deep Learning development environment with **TensorFlow 2.x**, **Keras**, **NumPy**, and **Matplotlib**.
2. Inspect dataset dimensions, feature distributions, label encodings, and pixel intensity ranges.
3. Perform data normalization to scale pixel values from $[0, 255]$ into $[0.0, 1.0]$ for numerical stability during gradient descent.
4. Visualize class balance and sample images with their ground-truth category titles.
5. Build, compile, train, and evaluate a baseline Feed-Forward Neural Network (Multilayer Perceptron) on Fashion-MNIST.

---

## 📂 Folder Structure
```
LAB1/
├── dataset/
│   ├── fashion_mnist_sample.csv    # Sample CSV representation (pixel features + label)
│   └── README.md                   # Complete dataset guide & loading methods
├── DL_LAB1.docx                    # VIT Pune practical report sheet
├── Tensorflow&Keras.ipynb          # Jupyter Notebook containing full execution
└── README.md                       # Comprehensive lab documentation
```

---

## 🏗️ Architecture & Pipeline Overview

```
Raw Fashion-MNIST Images (28×28 Grayscale)
                     │
                     ▼
             Pixel Normalization (/ 255.0)
                     │
                     ▼
           [Flatten Layer: 28×28 ➔ 784]
                     │
                     ▼
      [Dense Hidden Layer: 128 Neurons, ReLU]
                     │
                     ▼
     [Dense Output Layer: 10 Neurons, Softmax]
                     │
                     ▼
            Output Probabilities (10 Classes)
```

### Mathematical Formulation
1. **Min-Max Pixel Normalization:**
   $$X_{\text{norm}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}} = \frac{X}{255.0}$$
2. **Hidden Layer Transformation (ReLU):**
   $$z^{[1]} = W^{[1]} \cdot x + b^{[1]}, \quad a^{[1]} = \max(0, z^{[1]})$$
3. **Output Layer (Softmax):**
   $$\hat{y}_i = \frac{e^{z_i^{[2]}}}{\sum_{j=1}^{10} e^{z_j^{[2]}}}$$
4. **Loss Function (Sparse Categorical Cross-Entropy):**
   $$\mathcal{L} = -\sum_{i=1}^{N} \log(\hat{y}_{i, y_i})$$

---

## 📊 Dataset Details: Fashion-MNIST
Fashion-MNIST is a direct drop-in replacement for MNIST created by Zalando Research. It consists of $28 \times 28$ grayscale images of 10 fashion items.

- **Total Samples:** 70,000 images
- **Train Set:** 60,000 images
- **Test Set:** 10,000 images
- **Input Dimensions:** $(28, 28)$ single-channel grayscale
- **Number of Classes:** 10

### Class Mapping Table
| Class ID | Class Label | Sample Description |
|:---:|:---|:---|
| `0` | T-shirt/top | Short-sleeve casual tops |
| `1` | Trouser | Formal & casual trousers |
| `2` | Pullover | Long-sleeve sweaters & jumpers |
| `3` | Dress | Casual & formal dresses |
| `4` | Coat | Winter coats and overcoats |
| `5` | Sandal | Open-toed footwear |
| `6` | Shirt | Collared button-up shirts |
| `7` | Sneaker | Athletic trainers |
| `8` | Bag | Totes, handbags, backpacks |
| `9` | Ankle boot | High boots and ankle footwear |

---

## ⚙️ Step-by-Step Implementation Algorithm
1. **Import Libraries:** Import `tensorflow`, `numpy`, `matplotlib.pyplot`, and `fashion_mnist`.
2. **Load & Inspect Data:**
   - Retrieve `(X_train, y_train), (X_test, y_test)` using `fashion_mnist.load_data()`.
   - Inspect shapes: $(60000, 28, 28)$ for training and $(10000, 28, 28)$ for testing.
3. **Data Preprocessing & Normalization:**
   - Verify unscaled range: $[0, 255]$.
   - Normalize: `X_train = X_train / 255.0`, `X_test = X_test / 255.0`.
4. **Exploratory Visualization:**
   - Plot a $2 \times 5$ subplot grid of the first 10 training images with their string labels.
   - Plot class histogram distributions to confirm balanced representation ($6,000$ images per class).
5. **Model Architecture Definition:**
   - Layer 1: `tf.keras.layers.Flatten(input_shape=(28, 28))`
   - Layer 2: `tf.keras.layers.Dense(128, activation='relu')`
   - Layer 3: `tf.keras.layers.Dense(10, activation='softmax')`
6. **Compilation:**
   - Optimizer: `adam` (Adaptive Moment Estimation)
   - Loss: `sparse_categorical_crossentropy`
   - Metric: `accuracy`
7. **Model Training:** Fit the model for 10 epochs using `validation_split=0.1` or testing data.
8. **Evaluation:** Evaluate test loss and test accuracy; plot confusion matrix and training curves.

---

## 💻 Key Code Implementation

```python
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense
import matplotlib.pyplot as plt

# 1. Load Dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# 2. Normalize Pixel Values
X_train = X_train / 255.0
X_test = X_test / 255.0

# 3. Model Definition
model = Sequential([
    Flatten(input_shape=(28, 28), name="flatten_input"),
    Dense(128, activation='relu', name="hidden_layer"),
    Dense(10, activation='softmax', name="output_probabilities")
])

# 4. Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Summary & Train
model.summary()
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

# 6. Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}")
```

---

## 📈 Experimental Results & Observations
- **Initial Training Accuracy (Epoch 1):** $\approx 82.5\%$
- **Final Training Accuracy (Epoch 10):** $\approx 91.2\%$
- **Test Set Accuracy:** $\approx 88.4\%$
- **Test Set Loss:** $\approx 0.34$
- **Observations:**
  - Normalizing features from $[0, 255]$ to $[0, 1]$ prevents gradient explosion and enables faster convergence.
  - The model easily differentiates distinct silhouettes (e.g., Trousers, Bags) while misclassifications occur primarily between visually similar classes like `Shirt` (Class 6) vs. `T-shirt` (Class 0) or `Coat` (Class 4).

---

## 🚀 How to Run
1. Open terminal and navigate to this folder:
   ```bash
   cd LAB1
   ```
2. Launch Jupyter Notebook or Jupyter Lab:
   ```bash
   jupyter notebook "Tensorflow&Keras.ipynb"
   ```
3. Alternatively, upload `Tensorflow&Keras.ipynb` to [Google Colab](https://colab.research.google.com/) and run all cells sequentially.
