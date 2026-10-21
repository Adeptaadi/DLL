# Apple Inc. (AAPL) Stock Price Time-Series Dataset

## Overview
This dataset contains historical trading session records for Apple Inc. (`AAPL`) spanning daily stock market transactions. It serves as a benchmark sequential dataset for univariate and multivariate time-series forecasting using Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM) networks.

- **Ticker:** AAPL (NASDAQ)
- **Frequency:** Daily trading days (excluding weekends and market holidays)
- **Primary Target Feature:** `Close` (or `Adj Close`) price
- **Temporal Sequence Construction:** Look-back sliding window (e.g., $T = 60$ previous days to predict day $T+1$).

## Feature Schema
| Column | Type | Units | Description |
|:---|:---:|:---:|:---|
| `Date` | Date String | YYYY-MM-DD | Trading session date |
| `Open` | Float | USD ($) | Market opening price |
| `High` | Float | USD ($) | Highest price during session |
| `Low` | Float | USD ($) | Lowest price during session |
| `Close` | Float | USD ($) | Market closing price (target) |
| `Volume` | Integer | Shares | Total traded shares |

## Files in this Directory
- `aapl_stock_data.csv`: Daily historical OHLCV records for offline training and reproducible experiments.
- `README.md`: Dataset guide and extraction code.

## Loading in Python

### Method 1: Using the Local CSV File (Offline / Recommended)
```python
import pandas as pd

df = pd.read_csv("dataset/aapl_stock_data.csv", index_col="Date", parse_dates=True)
print(df.head())
close_prices = df[['Close']].values
```

### Method 2: Live Download via Yahoo Finance (`yfinance`)
```python
import yfinance as yf

df = yf.download("AAPL", start="2020-01-01", end="2024-12-31", progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
close_prices = df[['Close']].values
```
