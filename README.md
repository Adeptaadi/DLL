<div align="center">

# 🧠 Deep Learning Laboratory (CS-3051)
### Comprehensive Curriculum & Applied Deep Neural Architectures

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-red.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg?logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Course](https://img.shields.io/badge/VIT%20Pune-CSE--AI%20Sem%205-purple.svg)](https://www.vit.edu/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*A structured, hands-on repository covering foundational neural networks, backpropagation optimization, sequential time-series and NLP modeling, computer vision, transfer learning, vision transformers, and multimodal speech AI.*

---

**🏛️ Vishwakarma Institute of Technology (VIT), Pune**  
**🎓 Department of Computer Engineering (Artificial Intelligence)**  
**📌 Semester 5 | Academic Year: 2026–27**  
**👤 Student:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)

---

</div>

## 📑 Table of Contents
- [🌟 Course & Curriculum Overview](#-course--curriculum-overview)
- [🗺️ Deep Learning Evolution Roadmap](#️-deep-learning-evolution-roadmap)
- [📂 Complete Lab Index & Quick Links](#-complete-lab-index--quick-links)
- [🔬 Comprehensive Walkthrough of Assignments](#-comprehensive-walkthrough-of-assignments)
  - [Lab 1: TensorFlow/Keras Setup & Fashion-MNIST](#-lab-1-tensorflow--keras-environment-setup-preprocessing--fashion-mnist)
  - [Lab 2: Multilayer Perceptron on Iris Dataset](#-lab-2-multilayer-perceptron-mlp-for-multi-class-iris-classification)
  - [Lab 3: Forward Propagation, Backprop & Hyperparameter Tuning](#-lab-3-forward-propagation-backpropagation-dynamics--hyperparameter-tuning)
  - [Lab 4: LSTM Time-Series Stock Forecasting](#-lab-4-lstm-based-time-series-forecasting-for-financial-markets)
  - [Lab 5: Sequence Modeling: RNN vs LSTM vs GRU](#-lab-5-sequence-classification-comparative-study-rnn-vs-lstm-vs-gru)
  - [Lab 6: Convolutional Neural Networks on Plant Pathology](#-lab-6-convolutional-neural-networks-cnn-for-grapevine-disease-diagnosis)
  - [Lab 7: Transfer Learning with GPU Acceleration](#-lab-7-transfer-learning-with-pretrained-cnns--gpu-acceleration)
  - [Lab 8: Pre-trained BERT for Text Classification](#-lab-8-pre-trained-bert-for-multi-class-text-classification)
  - [Lab 9: Vision Transformer (ViT) vs Modern CNN](#-lab-9-vision-transformer-vit-vs-convolutional-neural-network-cnn)
  - [Lab 10: Multimodal Speech AI (STT & TTS Pipeline)](#-lab-10-multimodal-speech-ai-audio-classification-stt--tts-pipeline)
- [📊 Architectural Comparison Matrix](#-architectural-comparison-matrix)
- [🛠️ Tech Stack & Frameworks](#️-tech-stack--frameworks)
- [🚀 Local & Colab Setup Guide](#-local--colab-setup-guide)
- [📜 Academic Submission Reference](#-academic-submission-reference)

---

## 🌟 Course & Curriculum Overview

Deep Learning has revolutionized modern computing by replacing handcrafted feature engineering with hierarchical feature representation learned directly from data. 

This repository encapsulates the full semester practical curriculum designed to build end-to-end competencies across four major deep learning domains:

```
                               ┌────────────────────────────────────────────────────────┐
                               │           DEEP LEARNING LABORATORY SPECTRUM            │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
         ┌─────────────────────────┬───────────────────────┴───────────────────────┬─────────────────────────┐
         ▼                         ▼                                               ▼                         ▼
  [1. FOUNDATIONS]          [2. SEQUENCE MODELS]                            [3. COMPUTER VISION]      [4. MULTIMODAL & NLP]
  • Tensor Operations       • Autoregressive LSTM                           • Spatial 2D Conv         • Bidirectional BERT
  • Data Normalization      • Gating Mechanisms                             • Batch Normalization     • Self-Attention Heads
  • Backpropagation         • RNN vs LSTM vs GRU                            • Transfer Learning       • Vision Transformer (ViT)
  • Gradient Descent Rates  • Sentiment Analysis                            • ResNet50 / EfficientNet • Whisper STT & SpeechT5
```

---

## 🗺️ Deep Learning Evolution Roadmap

The 10 assignments follow a deliberate pedagogical progression from fundamental gradient optimization to state-of-the-art multimodal Foundation Models:

```mermaid
graph TD
    subgraph S1["Phase 1: Foundations & Optimization"]
        A["Lab 1: TF & Keras Setup"] --> B["Lab 2: Dense MLP Classifier"]
        B --> C["Lab 3: Backprop & Learning Rates"]
    end

    subgraph S2["Phase 2: Sequential & Temporal Models"]
        C --> D["Lab 4: LSTM Stock Forecasting"]
        D --> E["Lab 5: RNN vs LSTM vs GRU"]
    end

    subgraph S3["Phase 3: Computer Vision & Transfer Learning"]
        E --> F["Lab 6: 2D Deep CNN"]
        F --> G["Lab 7: Transfer Learning on GPU"]
    end

    subgraph S4["Phase 4: Attention, Transformers & Multimodal AI"]
        G --> H["Lab 8: Pretrained BERT NLP"]
        H --> I["Lab 9: Vision Transformer vs CNN"]
        I --> J["Lab 10: Speech STT & TTS Pipeline"]
    end
```

```
[Lab 1: TF/Keras Setup] ➔ [Lab 2: Dense MLP] ➔ [Lab 3: Backprop Calculus] ➔ [Lab 4: LSTM Time-Series] ➔ [Lab 5: RNN/LSTM/GRU]
                                                                                                               │
[Lab 10: Speech STT & TTS] ◄── [Lab 9: ViT vs CNN] ◄── [Lab 8: BERT Transformer] ◄── [Lab 7: Transfer Learning] ◄──────┘
```

---

## 📂 Complete Lab Index & Quick Links

| Lab | Practical Topic | Model Architecture | Dataset / Domain | Notebook | Dataset | Detailed Guide |
|:---:|:---|:---|:---|:---:|:---:|:---:|
| **Lab 1** | **TensorFlow & Keras Environment** | Flatten + Dense MLP (Softmax) | Fashion-MNIST (10 Classes) | [📓 Notebook](LAB1/Tensorflow&Keras.ipynb) | [📁 Data](LAB1/dataset/) | [📖 Guide](LAB1/README.md) |
| **Lab 2** | **Multilayer Perceptron (MLP)** | 2-Hidden-Layer MLP + ReLU | Fisher's Iris (150 Samples) | [📓 Notebook](LAB2/MLP_Iris.ipynb) | [📁 Data](LAB2/dataset/) | [📖 Guide](LAB2/README.md) |
| **Lab 3** | **Backprop & Hyperparameter Tuning** | Parametric MLP + Sigmoid | Breast Cancer Wisconsin | [📓 Notebook](LAB3/BackProp.ipynb) | [📁 Data](LAB3/dataset/) | [📖 Guide](LAB3/README.md) |
| **Lab 4** | **LSTM Time-Series Forecasting** | Stacked LSTM + Lookback Window | AAPL Stock OHLCV (Daily) | [📓 Notebook](LAB4/LSTM_TimeSeries.ipynb) | [📁 Data](LAB4/dataset/) | [📖 Guide](LAB4/README.md) |
| **Lab 5** | **Sequence Modeling: RNN/LSTM/GRU** | SimpleRNN vs LSTM vs GRU | IMDB Movie Reviews (50k) | [📓 Notebook](LAB5/RNN_LSTM_GRU_Comparison.ipynb) | [📁 Data](LAB5/dataset/) | [📖 Guide](LAB5/README.md) |
| **Lab 6** | **CNN for Plant Disease Diagnosis** | 4-Block Conv2D + BatchNorm | Grapevine Foliage (9,027 Img) | [📓 Notebook](LAB6/CNN.ipynb) | [📁 Data](LAB6/Original%20Data/) | [📖 Guide](LAB6/README.md) |
| **Lab 7** | **Transfer Learning with GPU** | VGG16, ResNet50, EfficientNetB0 | CIFAR-10 (60,000 Img) | [📓 Notebook](LAB7/TRNSF_LRNG-GPU-acc.ipynb) | [📁 Data](LAB7/dataset/) | [📖 Guide](LAB7/README.md) |
| **Lab 8** | **Pre-trained BERT for NLP** | BERT-Base-Uncased + Linear Head | AG News (4 Categories) | [📓 Notebook](LAB8/BERT_TextClassification.ipynb) | [📁 Data](LAB8/dataset/) | [📖 Guide](LAB8/README.md) |
| **Lab 9** | **Vision Transformer (ViT) vs CNN** | ViT Patch16-224 vs 3-Stage CNN | CIFAR-10 Vision Benchmark | [📓 Notebook](LAB9/ViT_vs_CNN.ipynb) | [📁 Data](LAB9/dataset/) | [📖 Guide](LAB9/README.md) |
| **Lab 10** | **Multimodal Speech AI (STT & TTS)** | MFCC-CNN + Whisper + SpeechT5 | Google Speech Commands | [📓 Notebook](LAB10/Audio_STT_TTS.ipynb) | [📁 Data](LAB10/dataset/) | [📖 Guide](LAB10/README.md) |

---

## 🔬 Comprehensive Walkthrough of Assignments

---

### 🧥 Lab 1: TensorFlow & Keras Environment Setup, Preprocessing & Fashion-MNIST
* **Directory:** [`LAB1/`](LAB1/) | **Notebook:** [`Tensorflow&Keras.ipynb`](LAB1/Tensorflow&Keras.ipynb) | **Dataset:** [`LAB1/dataset/`](LAB1/dataset/)
* **Core Concepts:** Framework initialization, GPU verification, tensor normalization, one-hot vs sparse categorical encodings.
* **The Problem:** Raw image pixels range from $[0, 255]$. Unscaled inputs cause ill-conditioned optimization landscapes, saturating activations and causing exploding or unstable gradients.
* **Architecture:** 
  $$\text{Input}(28 \times 28) \longrightarrow \text{Flatten}(784) \longrightarrow \text{Dense}(128, \text{ReLU}) \longrightarrow \text{Dense}(10, \text{Softmax})$$
* **Key Insight:** Min-Max normalization ($X / 255.0$) scales pixel intensities to $[0.0, 1.0]$, accelerating gradient descent convergence by over $4\times$.

> [!NOTE]
> Fashion-MNIST replaces standard MNIST digits with 10 clothing classes (t-shirts, trousers, pullovers, dresses, coats, sandals, shirts, sneakers, bags, ankle boots), introducing realistic intra-class variation and textural complexity.

---

### 🌸 Lab 2: Multilayer Perceptron (MLP) for Multi-Class Iris Classification
* **Directory:** [`LAB2/`](LAB2/) | **Notebook:** [`MLP_Iris.ipynb`](LAB2/MLP_Iris.ipynb) | **Dataset:** [`LAB2/dataset/`](LAB2/dataset/)
* **Core Concepts:** Dense Feed-Forward Neural Networks, Feature Standardization ($Z$-Score), Stratified Partitioning, Softmax Activation.
* **The Problem:** Tabular features with disparate physical scales (sepal and petal dimensions) bias weight updates toward high-variance dimensions unless standardized.
* **Architecture:**
  $$\mathbf{x} \in \mathbb{R}^4 \longrightarrow \text{Dense}(16, \text{ReLU}) \longrightarrow \text{Dense}(8, \text{ReLU}) \longrightarrow \text{Dense}(3, \text{Softmax})$$
* **Mathematical Takeaway:**
  Softmax converts logits $z_k$ into a true probability distribution satisfying $\sum_{k=1}^K \hat{y}_k = 1$:
  $$\hat{y}_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$
* **Observed Accuracy:** Reached $\mathbf{96.67\% - 100\%}$ validation accuracy on unseen test samples.

---

### ⚙️ Lab 3: Forward Propagation, Backpropagation Dynamics & Hyperparameter Tuning
* **Directory:** [`LAB3/`](LAB3/) | **Notebook:** [`BackProp.ipynb`](LAB3/BackProp.ipynb) | **Dataset:** [`LAB3/dataset/`](LAB3/dataset/)
* **Core Concepts:** Calculus of Backpropagation, Chain Rule, Learning Rate Dynamics ($\eta$), Optimization Trajectories, Epoch Budgets.
* **The Problem:** Understanding how gradients propagate backwards through hidden layers and how learning rate choice governs convergence vs divergence.
* **Mathematical Formulation (Chain Rule):**
  $$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{\partial \mathcal{L}}{\partial z^{[l]}} \cdot \left(a^{[l-1]}\right)^T, \quad \text{where } \frac{\partial \mathcal{L}}{\partial z^{[l]}} = \left( (W^{[l+1]})^T \frac{\partial \mathcal{L}}{\partial z^{[l+1]}} \right) \odot g'^{[l]}(z^{[l]})$$
* **Empirical Findings:**
  - $\eta = 0.1$: Step size too large; loss oscillates wildly around valleys.
  - $\eta = 0.01$: Rapid convergence with solid performance.
  - $\eta = 0.001$: **Sweet spot:** Smooth, monotonic loss reduction achieving $\mathbf{98.25\%}$ test accuracy on Breast Cancer Wisconsin diagnosis.

---

### 📈 Lab 4: LSTM-Based Time-Series Forecasting for Financial Markets
* **Directory:** [`LAB4/`](LAB4/) | **Notebook:** [`LSTM_TimeSeries.ipynb`](LAB4/LSTM_TimeSeries.ipynb) | **Dataset:** [`LAB4/dataset/`](LAB4/dataset/)
* **Core Concepts:** Sequential Autoregression, Look-Back Sliding Window, Gated Memory Cells, Min-Max Normalization, Inverting Predictions.
* **The Problem:** Financial and temporal sequences exhibit non-stationarity and long-term temporal dependencies that standard Feed-Forward Networks fail to model due to fixed input dimensions.
* **LSTM Gating Architecture:**
  1. **Forget Gate:** $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$ (What history to discard)
  2. **Input Gate:** $i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$ (What new information to store)
  3. **Candidate State:** $\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$
  4. **Cell State Update:** $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ (Gradient Highway)
  5. **Output Gate:** $o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(c_t)$
* **Result Metrics:** Achieved an **RMSE of $\$2.85 - \$3.50$** and a **MAPE of $1.8\% - 2.4\%$** on Apple Inc. (`AAPL`) daily closing stock prices.

---

### 🔄 Lab 5: Sequence Classification Comparative Study: RNN vs LSTM vs GRU
* **Directory:** [`LAB5/`](LAB5/) | **Notebook:** [`RNN_LSTM_GRU_Comparison.ipynb`](LAB5/RNN_LSTM_GRU_Comparison.ipynb) | **Dataset:** [`LAB5/dataset/`](LAB5/dataset/)
* **Core Concepts:** Word Tokenization, Dense Word Embeddings, Sequence Padding, Vanishing Gradients, Gated Recurrent Unit (GRU).
* **The Problem:** Simple recurrent nets suffer from exponential decay of gradients over time steps ($T > 20$), preventing them from capturing long-distance sentiment cues in movie reviews.
* **Comparative Summary:**

```
SimpleRNN:  [Input xt] ──► [Hidden ht = tanh(Whh·ht-1 + Wxh·xt)] ──► Loss of long-term memory
LSTM:       [Input xt] ──► [Forget Gate | Input Gate | Output Gate] + [Cell State ct]
GRU:        [Input xt] ──► [Reset Gate rt | Update Gate zt] (No separate cell state, 25% faster)
```

* **Experimental Benchmark:**
  - **SimpleRNN:** $\approx 64.2\%$ accuracy (failed on long reviews due to vanishing gradients).
  - **LSTM:** $\mathbf{87.2\%}$ accuracy, $\approx 75\text{s}$ training time.
  - **GRU:** $\mathbf{87.8\%}$ accuracy, $\approx 60\text{s}$ training time ($20\%$ faster than LSTM with fewer parameters).

---

### 🌿 Lab 6: Convolutional Neural Networks (CNN) for Grapevine Disease Diagnosis
* **Directory:** [`LAB6/`](LAB6/) | **Notebook:** [`CNN.ipynb`](LAB6/CNN.ipynb) | **Dataset:** [`LAB6/Original Data/`](LAB6/Original%20Data/) (9,027 Images)
* **Core Concepts:** 2D Convolutions, Kernels, Feature Hierarchy, MaxPooling, Batch Normalization, Dropout Regularization, Plant Pathology.
* **The Problem:** High-resolution RGB foliage images require translation-invariant spatial feature extraction (edges $\rightarrow$ textures $\rightarrow$ lesion shapes) without exploding parameter counts.
* **Pipeline Hierarchy:**
  ```
  Input (128×128×3) ➔ Data Augmentation (Flip, Rotate, Zoom)
    ➔ Conv2D(32, 3×3) + BatchNorm + MaxPool(2×2)
    ➔ Conv2D(64, 3×3) + BatchNorm + MaxPool(2×2)
    ➔ Conv2D(128, 3×3) + BatchNorm + MaxPool(2×2)
    ➔ Conv2D(256, 3×3) + BatchNorm + MaxPool(2×2)
    ➔ Flatten ➔ Dense(256) + Dropout(0.5) ➔ Dense(128) + Dropout(0.3) ➔ Dense(4, Softmax)
  ```
* **Performance:** Reached **$97.4\%$ test accuracy** across four classes (`Black Rot`, `ESCA`, `Healthy`, `Leaf Blight`) with saved production model [`grapevine_disease_cnn.keras`](LAB6/grapevine_disease_cnn.keras).

---

### ⚡ Lab 7: Transfer Learning with Pretrained CNNs & GPU Acceleration
* **Directory:** [`LAB7/`](LAB7/) | **Notebook:** [`TRNSF_LRNG-GPU-acc.ipynb`](LAB7/TRNSF_LRNG-GPU-acc.ipynb) | **Dataset:** [`LAB7/dataset/`](LAB7/dataset/)
* **Core Concepts:** Inductive Transfer, ImageNet Feature Priors, Frozen Feature Extractors, Global Average Pooling, Hardware GPU Acceleration.
* **The Problem:** Training deep 50-layer networks from scratch requires weeks on massive compute clusters. Transfer Learning leverages universal visual representations learned on 1.4 million images.
* **Architectures Compared on CIFAR-10:**
  1. **VGG16:** Uniform $3 \times 3$ convolutional stacks ($15.2\text{M}$ parameters).
  2. **ResNet50:** Residual identity skip-connections $\mathcal{H}(x) = \mathcal{F}(x) + x$, solving degradation in very deep networks ($24.1\text{M}$ parameters).
  3. **EfficientNetB0:** Compound scaling of depth, width, and resolution ($4.3\text{M}$ parameters).
* **Takeaway:** **EfficientNetB0** achieved top performance ($\mathbf{89.4\%}$) while consuming **$5.6\times$ fewer parameters** than ResNet50.

---

### 💬 Lab 8: Pre-trained BERT for Multi-Class Text Classification
* **Directory:** [`LAB8/`](LAB8/) | **Notebook:** [`BERT_TextClassification.ipynb`](LAB8/BERT_TextClassification.ipynb) | **Dataset:** [`LAB8/dataset/`](LAB8/dataset/)
* **Core Concepts:** Transformers, Bidirectional Self-Attention, WordPiece Tokenization, Masked Language Modeling, Fine-Tuning.
* **The Problem:** Recurrent networks process tokens sequentially (left-to-right or right-to-left), missing holistic bidirectional context where future words clarify preceding word meanings.
* **BERT Architecture:**
  - 12 Transformer Encoder Layers, 12 Attention Heads, 768 Hidden Dimensions, 110M Parameters.
  - Takes `[CLS]` token representation $\mathbf{h}_{[\text{CLS}]} \in \mathbb{R}^{768}$ and maps through a Dropout + Linear layer to 4 news categories (`World`, `Sports`, `Business`, `Sci/Tech`).
* **Self-Attention Mechanics:**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
* **Result:** Achieved **$93.6\%$ test accuracy** on the AG News benchmark in just 3 fine-tuning epochs with AdamW ($\text{lr} = 2 \times 10^{-5}$).

---

### 👁️ Lab 9: Vision Transformer (ViT) vs Convolutional Neural Network (CNN)
* **Directory:** [`LAB9/`](LAB9/) | **Notebook:** [`ViT_vs_CNN.ipynb`](LAB9/ViT_vs_CNN.ipynb) | **Dataset:** [`LAB9/dataset/`](LAB9/dataset/)
* **Core Concepts:** Vision Transformers (`google/vit-base-patch16-224`), Patch Extraction ($16 \times 16$), Linear Patch Embeddings, Inductive Bias vs Self-Attention.
* **The Paradigm Shift:**
  - **CNNs** rely on built-in inductive biases: **locality** (pixels close together are related) and **translation equivariance** (features are identical anywhere in an image).
  - **Vision Transformers** discard spatial inductive biases. Images are broken into a sequence of $196$ flattened patches $(16 \times 16 \times 3)$, projected linearly, and fed into standard Transformer encoders with learnable 1D position embeddings.
* **Empirical Comparison on CIFAR-10:**
  - **CNN (from scratch):** $\approx 80.5\%$ accuracy; lightweight ($\approx 115\text{K}$ params), ideal for mobile/edge.
  - **ViT (Pretrained ImageNet-21k):** $\mathbf{97.8\%}$ accuracy; captures long-range spatial correlations instantly at the cost of higher compute footprint ($86\text{M}$ params).

---

### 🎙️ Lab 10: Multimodal Speech AI: Audio Classification, STT & TTS Pipeline
* **Directory:** [`LAB10/`](LAB10/) | **Notebook:** [`Audio_STT_TTS.ipynb`](LAB10/Audio_STT_TTS.ipynb) | **Dataset:** [`LAB10/dataset/`](LAB10/dataset/)
* **Core Concepts:** Digital Acoustic Processing, Mel-Frequency Cepstral Coefficients (MFCCs), OpenAI Whisper (STT), Speech Synthesis (SpeechT5 / gTTS).
* **The Complete 4-Stage Pipeline:**
  ```
  Raw Audio Waveform (.wav, 16 kHz)
               │
               ├──────────────────────────────────────────────┐
               │                                              │
               ▼                                              ▼
    [Extract 40 MFCCs × 32 Frames]                 [Whisper Sequence-to-Sequence]
               │                                              │
               ▼                                              ▼
     [2D Audio CNN Classifier]                      Accurate Text Transcript
               │                                              │
               ▼                                              ▼
       Predicted Keyword                             [Response Generation]
               │                                              │
               └──────────────────────┬───────────────────────┘
                                      │
                                      ▼
                        [Neural Speech Synthesis Engine]
                                      │
                                      ▼
                         Synthesized Audio Response
  ```
* **Performance:**
  - MFCC-CNN keyword recognition accuracy: $\mathbf{94.2\%}$ across 10 spoken commands.
  - Whisper STT Word Error Rate: $\mathbf{< 4\%}$ on clear speech.
  - End-to-end voice assistant latency: $\mathbf{< 800\text{ms}}$ on standard hardware.

---

## 📊 Architectural Comparison Matrix

| Practical | Domain | Primary Operator | Input Shape | Pretrained Weights? | Primary Evaluation Metric | Typical Accuracy / Metric |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Lab 1** | Tabular / Image | Fully Connected | $(28, 28, 1)$ | ❌ No | Accuracy / Loss | $88.4\%$ Accuracy |
| **Lab 2** | Tabular | Dense / Softmax | $(4,)$ | ❌ No | Categorical Accuracy | $96.7\% - 100\%$ |
| **Lab 3** | Diagnostics | Backpropagation | $(30,)$ | ❌ No | Binary Cross-Entropy | $98.3\%$ Accuracy |
| **Lab 4** | Time-Series | Stacked LSTM | $(60, 1)$ | ❌ No | RMSE / MAE / MAPE | $\text{RMSE} \approx \$3.10$ |
| **Lab 5** | NLP Sentiment | RNN / LSTM / GRU | $(200,)$ | ❌ No | Binary Accuracy | GRU: $87.8\%$ |
| **Lab 6** | Computer Vision | 2D Convolutions | $(128, 128, 3)$ | ❌ No | Top-1 Accuracy / F1 | $97.4\%$ Accuracy |
| **Lab 7** | Computer Vision | Transfer CNNs | $(96, 96, 3)$ | ✅ ImageNet | Multi-Class Accuracy | EffNet: $89.4\%$ |
| **Lab 8** | NLP Text | Multi-Head Attention | $(128,)$ tokens | ✅ BERT-Base | Macro F1 / Accuracy | $93.6\%$ Accuracy |
| **Lab 9** | Vision | Vision Transformer | $(224, 224, 3)$ | ✅ ViT-Base | Top-1 Accuracy | ViT: $97.8\%$ |
| **Lab 10** | Multimodal Audio | MFCC-CNN + Whisper | $(40, 32, 1)$ & Audio | ✅ Whisper-Tiny | WER & Top-1 Accuracy | CNN: $94.2\%$ |

---

## 🛠️ Tech Stack & Frameworks

<div align="center">

| Category | Tools & Libraries |
|:---|:---|
| **Deep Learning Frameworks** | `TensorFlow 2.15+`, `Keras 3.x`, `PyTorch 2.x`, `TorchVision`, `Torchaudio` |
| **Transformers & Foundation Models** | `HuggingFace Transformers`, `HuggingFace Datasets`, `timm`, `openai-whisper` |
| **Audio & Speech Processing** | `librosa`, `soundfile`, `gTTS`, `scipy.signal` |
| **Data Manipulation & Metrics** | `NumPy`, `Pandas`, `Scikit-Learn`, `SciPy` |
| **Visualization & Reporting** | `Matplotlib`, `Seaborn`, `Jupyter Notebook` |

</div>

---

## 🚀 Local & Colab Setup Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Adeptaadi/DLL.git
cd DLL
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv dl_env
dl_env\Scripts\activate

# Linux / macOS
python3 -m venv dl_env
source dl_env/bin/activate
```

### 3. Install All Dependencies
```bash
pip install --upgrade pip
pip install tensorflow torch torchvision torchaudio transformers datasets timm \
            scikit-learn pandas numpy matplotlib seaborn yfinance librosa \
            soundfile gTTS openai-whisper jupyter
```

### 4. GPU Verification (Optional but Recommended)
Verify that TensorFlow and PyTorch detect your hardware accelerator:
```python
import tensorflow as tf
import torch

print("TensorFlow GPU:", tf.config.list_physical_devices('GPU'))
print("PyTorch CUDA:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
```

### 5. Running Any Lab Notebook
Navigate to any lab folder and launch Jupyter:
```bash
cd LAB6
jupyter notebook CNN.ipynb
```
> [!TIP]
> For computationally demanding assignments (**Lab 6, Lab 7, Lab 8, Lab 9, and Lab 10**), using **Google Colab** with a **T4 GPU** runtime is strongly recommended.

---

## 📜 Academic Submission Reference
*All assignments adhere to the official academic implementation guidelines of Vishwakarma Institute of Technology (VIT), Pune for Course CS-3051 (Deep Learning Laboratory).*

```
Student Name: Aditya Rana
PRN:          12413107
Roll No:      29
Department:   Computer Engineering (Artificial Intelligence)
Division:     E (Batch 1)
Semester:     5 (Academic Year 2026-27)
```

---

<div align="center">
⭐ <i>If you found this deep learning repository helpful, feel free to star the repo!</i> ⭐
</div>
