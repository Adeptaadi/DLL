# IMDB Movie Reviews Sentiment Dataset

## Overview
The Large Movie Review Dataset (commonly referred to as IMDB) is a benchmark dataset for binary sentiment classification. It contains 50,000 highly polarized reviews written by users on the Internet Movie Database (IMDb).

- **Total Reviews:** 50,000
  - Training Set: 25,000 reviews (12,500 positive, 12,500 negative)
  - Testing Set: 25,000 reviews (12,500 positive, 12,500 negative)
- **Target Label:** Binary (`0` = Negative, `1` = Positive)
- **Vocabulary Size (Common truncation):** Top 10,000 most frequent words
- **Sequence Padding Length:** Typically padded or truncated to $L = 200$ tokens

## Files in this Directory
- `imdb_sample.csv`: Sample text reviews with binary labels and raw text strings for quick testing.
- `README.md`: Dataset documentation and loading scripts.

## Loading in Python

### Method 1: Using Keras Pre-tokenized Dataset (Standard Benchmark)
```python
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

NUM_WORDS = 10000
MAX_LEN = 200

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=NUM_WORDS)

# Pad sequences to uniform length
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding='post', truncating='post')
X_test = pad_sequences(X_test, maxlen=MAX_LEN, padding='post', truncating='post')

print(f"X_train shape: {X_train.shape}")  # (25000, 200)
print(f"X_test shape:  {X_test.shape}")   # (25000, 200)
```

### Method 2: Loading Local CSV Sample
```python
import pandas as pd

df = pd.read_csv("dataset/imdb_sample.csv")
print(df[["sentiment", "label", "review"]])
```
