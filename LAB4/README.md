# Lab 4: LSTM-Based Time-Series Forecasting

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Develop an LSTM-based deep neural network architecture for univariate time-series forecasting using historical stock price data (Apple Inc. – AAPL). Formulate a sliding-window look-back dataset, scale features via Min-Max Normalization, train a stacked LSTM with Dropout regularization, and evaluate predictions using RMSE, MAE, and MAPE against actual closing prices.

---

## 🎯 Objectives
1. Understand sequential data characteristics: temporal order, autocorrelation, non-stationarity, and seasonality.
2. Resolve the vanishing/exploding gradient problems inherent to vanilla RNNs through gating mechanisms (Forget, Input, and Output gates).
3. Transform a 1D continuous time series into supervised learning pairs using a sliding window $(X_{t-W:t} \rightarrow y_t)$.
4. Implement a **Stacked LSTM** architecture with `return_sequences=True` and Dropout regularization to avoid overfitting.
5. Evaluate forecasting precision using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and Mean Absolute Percentage Error (MAPE).

---

## 📂 Folder Structure
```
LAB4/
├── dataset/
│   ├── aapl_stock_data.csv       # Historical daily OHLCV stock records
│   └── README.md                 # Dataset guide & yfinance API download instructions
├── DL_LAB4.docx                  # VIT Pune practical report sheet
├── LSTM_TimeSeries.ipynb         # Executed Jupyter Notebook
└── README.md                     # Comprehensive lab documentation
```

---

## 🏗️ Architecture & Mathematical Theory

```
Look-Back Window [t-60, t-59, ..., t-1] (Batch Size × 60 × 1)
                               │
                               ▼
        [LSTM Layer 1: 50 Units, return_sequences=True]
                               │
                               ▼
                   [Dropout Layer: Rate = 0.2]
                               │
                               ▼
        [LSTM Layer 2: 50 Units, return_sequences=False]
                               │
                               ▼
                   [Dropout Layer: Rate = 0.2]
                               │
                               ▼
               [Dense Hidden Layer: 25 Neurons]
                               │
                               ▼
             [Dense Output Layer: 1 Neuron (Linear)]
                               │
                               ▼
                 Predicted Close Price at Time t
```

### LSTM Mathematical Gating Formulation
Given input vector $x_t$ at time $t$, previous hidden state $h_{t-1}$, and previous cell state $c_{t-1}$:
1. **Forget Gate:**
   $$f_t = \sigma\left(W_f \cdot [h_{t-1}, x_t] + b_f\right)$$
2. **Input Gate & Candidate State:**
   $$i_t = \sigma\left(W_i \cdot [h_{t-1}, x_t] + b_i\right)$$
   $$\tilde{c}_t = \tanh\left(W_c \cdot [h_{t-1}, x_t] + b_c\right)$$
3. **Cell State Update:**
   $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
4. **Output Gate & Hidden State:**
   $$o_t = \sigma\left(W_o \cdot [h_{t-1}, x_t] + b_o\right)$$
   $$h_t = o_t \odot \tanh(c_t)$$

### Evaluation Metrics
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}$$
- **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$$
- **Mean Absolute Percentage Error (MAPE):**
  $$\text{MAPE} = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

---

## ⚙️ Step-by-Step Algorithm
1. **Data Acquisition:** Download AAPL daily prices from Yahoo Finance or load `dataset/aapl_stock_data.csv`.
2. **Train/Test Splitting (Chronological):** Reserve first 80% chronologically for training and final 20% for testing. (Crucial: Never shuffle sequential data).
3. **Scaling:** Fit `MinMaxScaler(feature_range=(0, 1))` strictly on the training set and transform both train and test.
4. **Sliding Window Generation:**
   - Define look-back parameter (e.g., $W = 60$).
   - Construct pairs: $X[i] = \text{prices}[i-W : i]$, $y[i] = \text{prices}[i]$.
   - Reshape input into 3D tensor: `(samples, time_steps, features)`.
5. **Model Architecture:**
   - LSTM 1: 50 units, `return_sequences=True`, input shape `(60, 1)`
   - Dropout: 0.2
   - LSTM 2: 50 units, `return_sequences=False`
   - Dropout: 0.2
   - Dense: 25 units, ReLU
   - Dense: 1 unit, Linear activation
6. **Compilation & Training:**
   - Optimizer: `Adam(learning_rate=0.001)`
   - Loss: `mean_squared_error`
   - Train for 25–40 epochs with batch size 32.
7. **Inference & Inverse Scaling:** Generate test predictions and invert scale using `scaler.inverse_transform()`.
8. **Visualization:** Plot Actual vs. Predicted curves and compute RMSE, MAE, MAPE.

---

## 💻 Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 1. Load Data
df = pd.read_csv("dataset/aapl_stock_data.csv")
data = df[['Close']].values

# 2. Chronological Split (80% Train, 20% Test)
train_len = int(len(data) * 0.8)
train_data = data[:train_len]
test_data = data[train_len:]

# 3. Min-Max Normalization
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

# 4. Create Sliding Window Sequences
def create_sequences(dataset, window=60):
    X, y = [], []
    for i in range(window, len(dataset)):
        X.append(dataset[i-window:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_scaled, 60)
# Append end of training to test set to ensure continuous window
full_test = np.concatenate([train_scaled[-60:], test_scaled], axis=0)
X_test, y_test = create_sequences(full_test, 60)

# Reshape to (samples, time_steps, features)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# 5. Build Stacked LSTM
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25, activation='relu'),
    Dense(1)
])

# 6. Compile & Fit
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, batch_size=32, epochs=25, validation_data=(X_test, y_test), verbose=1)

# 7. Inverse Transform & Metrics
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
mae = mean_absolute_error(y_actual, y_pred)
mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100

print(f"RMSE: ${rmse:.2f} | MAE: ${mae:.2f} | MAPE: {mape:.2f}%")
```

---

## 📈 Experimental Results & Observations
- **Root Mean Squared Error (RMSE):** $\approx \$2.85 - \$3.50$
- **Mean Absolute Error (MAE):** $\approx \$2.10 - \$2.60$
- **Mean Absolute Percentage Error (MAPE):** $\approx 1.8\% - 2.4\%$
- **Observations:**
  - The stacked LSTM closely tracks macro trends, momentum shifts, and short-term volatility.
  - Due to the one-step-ahead sliding window, there is an inherent minor lag (often 1 day phase lag), which is expected in autoregressive deep learning models.
  - Adding Dropout ($0.2$) effectively prevented the network from memorizing local noise.

---

## 🚀 How to Run
```bash
cd LAB4
jupyter notebook "LSTM_TimeSeries.ipynb"
```
Or execute in Google Colab with GPU hardware accelerator enabled.
