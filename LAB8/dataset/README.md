# AG News Classification Dataset

## Overview
The AG News dataset is a standard topic classification benchmark constructed from over 2,000 news sources by Antonio Gulli. The dataset categorizes news articles into 4 balanced classes: World, Sports, Business, and Science/Technology.

- **Total Samples:** 127,600 news items
  - Training Set: 120,000 items (30,000 per class)
  - Test Set: 7,600 items (1,900 per class)
- **Number of Classes:** 4 distinct news categories
- **Columns:** `category_id`, `category_name`, `title`, `description`

## Class Definitions
| Class ID | Category Name | Description |
|:---:|:---|:---|
| `0` | `World` | International affairs, diplomacy, geopolitics, global news |
| `1` | `Sports` | Football, basketball, Olympics, athletics, tournaments |
| `2` | `Business` | Financial markets, stocks, macroeconomic reports, corporate earnings |
| `3` | `Sci/Tech` | Science, space exploration, software, AI, hardware, cybersecurity |

## Files in this Directory
- `ag_news_sample.csv`: Curated sample records with titles, descriptions, category IDs, and names.
- `README.md`: Dataset guide and Hugging Face loading script.

## Loading in Python via Hugging Face `datasets`
```python
from datasets import load_dataset

dataset = load_dataset("ag_news")
train_data = dataset["train"]
test_data = dataset["test"]

print(f"Train samples: {len(train_data)}")  # 120,000
print(f"Test samples:  {len(test_data)}")   # 7,600
print("Example record:", train_data[0])
```

## Loading via Pandas (Local Sample)
```python
import pandas as pd

df = pd.read_csv("dataset/ag_news_sample.csv")
print(df[["category_name", "title", "description"]])
```
