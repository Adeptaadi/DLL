# Grapevine Disease Image Dataset

## Overview
This dataset contains high-resolution field photographs of grapevine leaves categorized across three common fungal disease conditions and healthy control foliage. The complete dataset is stored directly inside the parent folder under `LAB6/Original Data/`.

- **Total Images:** 9,027 RGB images
- **Train Split:** 7,222 images (80%) located at `LAB6/Original Data/train/`
- **Test Split:** 1,805 images (20%) located at `LAB6/Original Data/test/`
- **Image Format:** High-resolution RGB images (preprocessed to $128 \times 128$ or $224 \times 224$ pixels)
- **Number of Classes:** 4 distinct diagnostic categories

## Class Distribution Breakdown

| Class ID | Directory Name | Botanical Disease / Category | Train Count | Test Count | Total Images |
|:---:|:---|:---|:---:|:---:|:---:|
| `0` | `Black Rot` | *Guignardia bidwellii* (Black Rot) | 1,888 | 472 | 2,360 |
| `1` | `ESCA` | *Phaeomoniella chlamydospora* (Black Measles / Esca) | 1,920 | 480 | 2,400 |
| `2` | `Healthy` | Healthy Uninfected Grape Leaves | 1,692 | 423 | 2,115 |
| `3` | `Leaf Blight` | *Pseudocercospora cladosporioides* (Isariopsis Cladosporium) | 1,722 | 430 | 2,152 |
| **Total** | - | - | **7,222** | **1,805** | **9,027** |

## Directory Organization
```
LAB6/
├── Original Data/
│   ├── train/
│   │   ├── Black Rot/      (1,888 images)
│   │   ├── ESCA/           (1,920 images)
│   │   ├── Healthy/        (1,692 images)
│   │   └── Leaf Blight/    (1,722 images)
│   └── test/
│       ├── Black Rot/      (472 images)
│       ├── ESCA/           (480 images)
│       ├── Healthy/        (423 images)
│       └── Leaf Blight/    (430 images)
└── dataset/
    ├── classes.csv         # Detailed tabular overview & pathological symptoms
    └── README.md           # Dataset documentation & loader pipeline
```

## Loading in Python

### Using `tf.keras.utils.image_dataset_from_directory`
```python
import tensorflow as tf

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "Original Data/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "Original Data/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

# Rescale pixel intensities to [0, 1]
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))
```
