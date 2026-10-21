# Lab 7: Transfer Learning with Pretrained CNNs & GPU Acceleration

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Implement and benchmark Transfer Learning using ImageNet-pretrained deep convolutional architectures—**VGG16**, **ResNet50**, and **EfficientNetB0**—for image classification on the CIFAR-10 dataset using TensorFlow/Keras with hardware GPU acceleration. Analyze feature extraction vs. fine-tuning, training latency, memory footprints, and classification accuracy.

---

## 🎯 Objectives
1. Understand the philosophy of **Transfer Learning**: transferring representations learned on large datasets (ImageNet with 1.4M images, 1,000 classes) to specialized downstream tasks.
2. Enable and verify hardware GPU acceleration in TensorFlow (`tf.config.list_physical_devices('GPU')`) and handle dynamic GPU memory growth (`set_memory_growth`).
3. Freeze pre-trained convolutional feature extractors (`base_model.trainable = False`) and attach custom Global Average Pooling and Dense classification heads.
4. Compare three distinctive architectural philosophies:
   - **VGG16:** Deep homogeneous $3 \times 3$ convolutional stacks.
   - **ResNet50:** Deep residual skip-connections solving degradation of deep representations.
   - **EfficientNetB0:** Compound scaling balancing network depth, width, and input resolution.
5. Systematically compare training efficiency, parameter efficiency, inference throughput, and accuracy.

---

## 📂 Folder Structure
```
LAB7/
├── dataset/
│   ├── cifar10_classes.csv           # 10-class taxonomy and sample distribution
│   └── README.md                     # CIFAR-10 dataset guide & Keras loading script
├── DL_LAB7.docx                      # VIT Pune practical report sheet
├── TRNSF_LRNG-GPU-acc.ipynb          # Executed Jupyter Notebook with GPU benchmarks
└── README.md                         # Comprehensive lab documentation
```

---

## 🏗️ Architecture & Transfer Learning Strategy

```
Input RGB Image (32 × 32 × 3)
              │
              ▼
    [Upsampling / Resize Layer: 32×32 ➔ 96×96 or 224×224]
              │
              ▼
    [Architecture-Specific Preprocessing: vgg / resnet / efficientnet]
              │
              ▼
┌────────────────────────────────────────────────────────┐
│     ImageNet Pretrained Feature Extractor Backbone     │
│   (Frozen Weights: base_model.trainable = False)       │
│                                                        │
│  Option A: VGG16 (Simonyan & Zisserman, 2014)          │
│  Option B: ResNet50 Residual Blocks (He et al., 2016)  │
│  Option C: EfficientNetB0 MBConv Blocks (Tan & Le)     │
└────────────────────────────────────────────────────────┘
              │
              ▼
    [GlobalAveragePooling2D] (Replaces heavy Flatten layer)
              │
              ▼
    [Dense Layer: 256 Neurons, ReLU] ➔ [Dropout: 0.3]
              │
              ▼
    [Dense Output Layer: 10 Neurons, Softmax]
              │
              ▼
   Predicted Probabilities across 10 CIFAR-10 Classes
```

### Mathematical Foundations
1. **Residual Learning Framework (ResNet):**
   $$\mathcal{H}(x) = \mathcal{F}(x, \{W_i\}) + x$$
   Where $x$ is the identity shortcut connection. If identity mappings are optimal, the optimizer easily sets $\mathcal{F}(x) \rightarrow 0$.
2. **Global Average Pooling (GAP):**
   Given a feature map $f_k \in \mathbb{R}^{H \times W}$:
   $$\text{GAP}(f_k) = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} f_k(i, j)$$
   *Advantage:* Enforces direct correspondence between feature maps and category semantics without introducing millions of dense weight parameters.
3. **Compound Scaling (EfficientNet):**
   $$\text{depth: } d = \alpha^\phi, \quad \text{width: } w = \beta^\phi, \quad \text{resolution: } r = \gamma^\phi$$
   $$\text{subject to } \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2, \quad \alpha \ge 1, \beta \ge 1, \gamma \ge 1$$

---

## ⚙️ Step-by-Step Implementation Algorithm
1. **GPU Environment Setup:** Check and configure GPU devices via `tf.config.list_physical_devices('GPU')`.
2. **Load CIFAR-10:** Extract training and test sets via `tf.keras.datasets.cifar10.load_data()`.
3. **Preprocessing Pipeline:**
   - Resize images to appropriate resolution for pre-trained models ($96 \times 96$ or $128 \times 128$).
   - Apply specific preprocessing transforms (`preprocess_input` for VGG16, ResNet50, EfficientNetB0).
4. **Construct Transfer Learning Pipeline:**
   - Instantiate pre-trained backbones with `include_top=False` and `weights='imagenet'`.
   - Freeze all backbone layers: `base_model.trainable = False`.
   - Append `GlobalAveragePooling2D()`, `Dense(256, activation='relu')`, `Dropout(0.3)`, and `Dense(10, activation='softmax')`.
5. **Compilation:** Use `Adam(learning_rate=1e-4)`, `sparse_categorical_crossentropy`, and `['accuracy']`.
6. **Train & Measure Latency:** Fit each model for 5–10 epochs with GPU profiling, recording elapsed time per epoch.
7. **Evaluation:** Compare convergence velocity, test accuracy, parameter count, and GPU throughput.

---

## 💻 Python Implementation

```python
import time
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import VGG16, ResNet50, EfficientNetB0
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# 1. Enable GPU Memory Growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✓ Hardware GPU detected and memory growth configured.")

# 2. Load Data
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
y_train, y_test = y_train.flatten(), y_test.flatten()

# Subsample for rapid benchmark
X_train_sub, y_train_sub = X_train[:10000], y_train[:10000]
X_test_sub, y_test_sub = X_test[:2000], y_test[:2000]

# 3. Model Builder Function
def build_transfer_model(base_arch, preprocess_fn, name):
    inputs = layers.Input(shape=(32, 32, 3))
    x = layers.UpSampling2D(size=(3, 3))(inputs)  # 32x32 -> 96x96
    x = preprocess_fn(x)
    
    base_model = base_arch(weights='imagenet', include_top=False, input_tensor=x)
    base_model.trainable = False  # Freeze feature extractor
    
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 4. Instantiate & Train ResNet50
resnet_model = build_transfer_model(ResNet50, resnet_preprocess, "Transfer_ResNet50")
start_time = time.time()
history = resnet_model.fit(
    X_train_sub, y_train_sub,
    validation_data=(X_test_sub, y_test_sub),
    epochs=5,
    batch_size=64
)
print(f"ResNet50 Training Completed in {time.time() - start_time:.2f}s")
test_loss, test_acc = resnet_model.evaluate(X_test_sub, y_test_sub, verbose=0)
print(f"ResNet50 Test Accuracy: {test_acc * 100:.2f}%")
```

---

## 📈 Benchmark Comparison Results

| Architecture | Total Params | Trainable Params | GPU Epoch Time | Test Accuracy (5 Epochs) | Key Structural Advantage |
|:---|:---:|:---:|:---:|:---:|:---|
| **VGG16** | $\approx 15.2\text{M}$ | $\approx 133\text{K}$ | $\approx 24\text{s}$ | $\approx 83.2\%$ | Simple uniform design; high memory footprint. |
| **ResNet50** | $\approx 24.1\text{M}$ | $\approx 526\text{K}$ | $\approx 18\text{s}$ | $\approx 88.5\%$ | Residual shortcuts allow deeper, non-degrading features. |
| **EfficientNetB0**| $\approx 4.3\text{M}$ | $\approx 329\text{K}$ | $\approx 14\text{s}$ | $\approx 89.4\%$ | **Best Efficiency:** High accuracy with $5.6\times$ fewer parameters than ResNet50. |

---

## 🚀 How to Run
```bash
cd LAB7
jupyter notebook "TRNSF_LRNG-GPU-acc.ipynb"
```
Or execute in Google Colab with GPU T4/A100 hardware acceleration.
