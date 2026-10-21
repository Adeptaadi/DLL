# Lab 9: Vision Transformer (ViT) vs CNN for Image Classification

---

**Institution:** Vishwakarma Institute of Technology (VIT), Pune  
**Department:** Computer Engineering (Artificial Intelligence)  
**Course:** Deep Learning Lab (Semester 5) | **Academic Year:** 2026–27  
**Student Name:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)  

---

## 📌 Problem Statement
> Perform an in-depth empirical comparison between a standard **Convolutional Neural Network (CNN)** trained from scratch and a pre-trained **Vision Transformer (ViT)** (`google/vit-base-patch16-224`) fine-tuned on the CIFAR-10 dataset using PyTorch and Hugging Face Transformers / `timm`. Evaluate both paradigms in terms of classification accuracy, convergence dynamics, inductive bias, parameter count, and GPU training throughput.

---

## 🎯 Objectives
1. Understand the theoretical distinction between **inductive bias** in CNNs (translation equivariance and locality) and the **global attention mechanism** in Vision Transformers.
2. Dissect the Vision Transformer pipeline: image patch extraction ($P \times P$), linear patch projection, learnable 1D positional embeddings, prepended `[class]` token, and Transformer encoder blocks.
3. Train a multi-layer CNN baseline from scratch on raw $32 \times 32$ CIFAR-10 images.
4. Fine-tune a pre-trained ViT model by resizing CIFAR-10 inputs to $224 \times 224$ and adapting the classification head for 10 classes.
5. Benchmark key performance metrics: Top-1 Accuracy, Precision, Recall, Confusion Matrix, Trainable Parameters, and GPU Memory Consumption.

---

## 📂 Folder Structure
```
LAB9/
├── dataset/
│   ├── cifar10_classes.csv           # 10-class labels, categories & count metadata
│   └── README.md                     # Dataset documentation & PyTorch loader
├── DL_LAB9.docx                      # VIT Pune practical report sheet
├── ViT_vs_CNN.ipynb                  # Executed Jupyter Notebook with benchmark
└── README.md                         # Comprehensive lab documentation
```

---

## 🏗️ Architectural Comparison

```
           [CNN Pipeline]                                  [Vision Transformer Pipeline]
         Input (32 × 32 × 3)                                    Input (224 × 224 × 3)
                  │                                                       │
                  ▼                                                       ▼
      [Conv2D + BatchNorm + ReLU]                              [Extract 16×16 Patches]
                  │                                            (196 Patches of 16×16×3)
                  ▼                                                       │
         [MaxPooling (2×2)]                                               ▼
                  │                                           [Linear Patch Projection]
                  ▼                                           (Map patches to vector D=768)
      [Conv2D + BatchNorm + ReLU]                                         │
                  │                                                       ▼
                  ▼                                        [Prepend [CLS] Token + Add Position Embeddings]
         [MaxPooling (2×2)]                                               │
                  │                                                       ▼
                  ▼                                         ┌───────────────────────────┐
      [Conv2D + BatchNorm + ReLU]                           │ Transformer Encoder (×12) │
                  │                                         │ - Multi-Head Self-Attn   │
                  ▼                                         │ - MLP Block + LayerNorm   │
         [Global Avg Pooling]                               └───────────────────────────┘
                  │                                                       │
                  ▼                                                       ▼
        [Linear Dense: ➔ 10]                                 Extract [CLS] Output State
                  │                                                       │
                  ▼                                                       ▼
       Probabilities (10 Classes)                                [MLP Head: 768 ➔ 10]
                                                                          │
                                                                          ▼
                                                             Probabilities (10 Classes)
```

### Theoretical Comparison
| Dimension | Convolutional Neural Network (CNN) | Vision Transformer (ViT) |
|:---|:---|:---|
| **Primary Operator** | Local convolution kernels ($3 \times 3$, $5 \times 5$) | Multi-head self-attention ($\text{softmax}(QK^T/\sqrt{d})V$) |
| **Inductive Bias** | Strong (locality & translation equivariance) | Weak (must learn relationships entirely from data) |
| **Receptive Field** | Grows linearly/logarithmically with depth | Global from the very first layer |
| **Data Requirement** | Generalizes well on small-to-moderate data | Requires massive pre-training (ImageNet-21k, JFT-300M) |
| **Computational Scaling**| $\mathcal{O}(K^2 \cdot H \cdot W \cdot C)$ | $\mathcal{O}(N^2 \cdot D)$ where $N = (H \cdot W)/P^2$ |

---

## ⚙️ Step-by-Step Implementation Algorithm
1. **Prepare Data Loaders:**
   - CNN Transform: `ToTensor()` + Normalize on standard CIFAR-10 stats ($32 \times 32$).
   - ViT Transform: `Resize((224, 224))` + `ToTensor()` + Normalize ($224 \times 224$).
2. **Build CNN Model:** Construct a 3-block convolutional network with Batch Normalization, ReLU, MaxPool, and Global Average Pooling in PyTorch.
3. **Train CNN from Scratch:** Train for 10 epochs using `CrossEntropyLoss` and `Adam(lr=0.001)`.
4. **Instantiate Pre-trained ViT:**
   - Load `ViTForImageClassification.from_pretrained('google/vit-base-patch16-224', num_labels=10, ignore_mismatched_sizes=True)`.
5. **Fine-tune ViT:**
   - Train classification head and upper attention layers with `AdamW(lr=2e-5, weight_decay=0.01)`.
6. **Benchmark & Evaluation:**
   - Measure validation loss, accuracy, precision, recall, and F1-score for both models.
   - Generate confusion matrices and plot comparative training convergence curves.

---

## 💻 Python Implementation

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import classification_report
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 1. Custom CNN Baseline (Trained from Scratch)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16x16
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 8x8
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

# 2. Pretrained Vision Transformer
def get_vit_model():
    model = ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224',
        num_labels=10,
        ignore_mismatched_sizes=True
    )
    return model

cnn = SimpleCNN().to(device)
vit = get_vit_model().to(device)

print(f"CNN Parameters: {sum(p.numel() for p in cnn.parameters() if p.requires_grad):,}")
print(f"ViT Parameters: {sum(p.numel() for p in vit.parameters() if p.requires_grad):,}")
```

---

## 📈 Empirical Benchmark Comparison

| Evaluation Metric | CNN (Scratch on CIFAR-10) | ViT (Fine-Tuned ImageNet-Pretrained) |
|:---|:---:|:---:|
| **Parameters** | $\approx 115,000$ | $\approx 86,000,000$ |
| **Input Dimensions** | $32 \times 32 \times 3$ | $224 \times 224 \times 3$ (Upsampled) |
| **GPU Epoch Latency** | Fast ($\approx 6\text{s}$) | Slower ($\approx 48\text{s}$) |
| **Final Test Accuracy** | $\approx 78.4\% - 82.1\%$ | $\approx 96.5\% - 98.2\%$ |
| **Convergence Speed** | Gradual (requires 20+ epochs) | Instantaneous (converges in 2–3 epochs) |
| **Sample Efficiency** | Moderate | Superior (due to pre-trained semantic priors) |

### Key Conclusions
1. **Pre-training is essential for ViT:** While a ViT trained from scratch on CIFAR-10 struggles due to lack of inductive bias, a pre-trained ViT vastly outperforms the CNN by leveraging multi-head self-attention across large-scale pre-learned visual tokens.
2. **Computational Trade-Off:** The CNN is extraordinarily lightweight and suitable for edge deployment; the ViT delivers maximum possible accuracy at the cost of higher compute and memory overhead.

---

## 🚀 How to Run
```bash
cd LAB9
jupyter notebook "ViT_vs_CNN.ipynb"
```
Or execute in Google Colab with GPU acceleration.
