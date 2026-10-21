# Deep Learning Laboratory (CS-3051)

**Vishwakarma Institute of Technology (VIT), Pune**  
**Department of Computer Engineering (Artificial Intelligence)**  
**Semester 5 | Academic Year: 2026–27**  
**Student:** Aditya Rana | **PRN:** 12413107 | **Roll No:** 29 | **Division:** E (Batch 1)

---

## 📖 Overview
This repository contains the complete laboratory curriculum for the **Deep Learning Lab** course. It covers foundational neural networks, backpropagation mechanics, sequential modeling (RNN/LSTM/GRU), computer vision (CNN, Transfer Learning, Vision Transformers), natural language processing (BERT), and speech & multimodal AI (Whisper STT & Speech Synthesis).

Each practical folder includes:
1. **Interactive Jupyter Notebook (`.ipynb`)** with step-by-step code, inline visualizations, training curves, and output logs.
2. **Dataset Directory (`dataset/`)** with offline data files (CSV, sample batches, metadata) and dedicated loading instructions.
3. **Comprehensive Lab Documentation (`README.md`)** detailing problem statements, mathematical theory, model architectures, algorithms, benchmark tables, and run guides.
4. **Official VIT Submission Document (`.docx`)** corresponding to the practical implementation sheet.

---

## 📑 Lab Navigation Index

| Lab | Practical Title | Key Architecture | Dataset | Notebook | Dataset Guide | Detailed README |
|:---:|:---|:---|:---|:---:|:---:|:---:|
| **Lab 1** | TensorFlow & Keras Setup, Preprocessing & Evaluation | Feed-Forward MLP (Dense + Flatten) | Fashion-MNIST (10 Classes) | [Notebook](LAB1/Tensorflow&Keras.ipynb) | [Dataset](LAB1/dataset/) | [Lab 1 README](LAB1/README.md) |
| **Lab 2** | Multilayer Perceptron for Iris Classification | 2-Hidden-Layer MLP + Softmax | Fisher's Iris (150 Samples) | [Notebook](LAB2/MLP_Iris.ipynb) | [Dataset](LAB2/dataset/) | [Lab 2 README](LAB2/README.md) |
| **Lab 3** | Forward Propagation & Backpropagation Dynamics | Parametric MLP (Sigmoid Output) | Breast Cancer Wisconsin | [Notebook](LAB3/BackProp.ipynb) | [Dataset](LAB3/dataset/) | [Lab 3 README](LAB3/README.md) |
| **Lab 4** | LSTM-Based Time-Series Stock Forecasting | Stacked LSTM + Sliding Window | Apple Inc. (AAPL) OHLCV | [Notebook](LAB4/LSTM_TimeSeries.ipynb) | [Dataset](LAB4/dataset/) | [Lab 4 README](LAB4/README.md) |
| **Lab 5** | Sequence Classification: RNN vs LSTM vs GRU | SimpleRNN, LSTM, GRU + Embedding | IMDB Movie Reviews (50k) | [Notebook](LAB5/RNN_LSTM_GRU_Comparison.ipynb) | [Dataset](LAB5/dataset/) | [Lab 5 README](LAB5/README.md) |
| **Lab 6** | CNN for Grapevine Leaf Disease Classification | 4-Stage Conv2D + BatchNorm + Dropout | Grapevine Leaves (9,027 images) | [Notebook](LAB6/CNN.ipynb) | [Dataset](LAB6/dataset/) | [Lab 6 README](LAB6/README.md) |
| **Lab 7** | Transfer Learning with Pretrained CNNs & GPU Acceleration | VGG16, ResNet50, EfficientNetB0 | CIFAR-10 (60,000 images) | [Notebook](LAB7/TRNSF_LRNG-GPU-acc.ipynb) | [Dataset](LAB7/dataset/) | [Lab 7 README](LAB7/README.md) |
| **Lab 8** | Pre-trained BERT for Multi-Class Text Classification | BERT-Base-Uncased + Linear Head | AG News (4 News Categories) | [Notebook](LAB8/BERT_TextClassification.ipynb) | [Dataset](LAB8/dataset/) | [Lab 8 README](LAB8/README.md) |
| **Lab 9** | Vision Transformer (ViT) vs CNN Image Classification | ViT (Patch16-224) vs 3-Stage CNN | CIFAR-10 Benchmark | [Notebook](LAB9/ViT_vs_CNN.ipynb) | [Dataset](LAB9/dataset/) | [Lab 9 README](LAB9/README.md) |
| **Lab 10** | Audio Classification with Speech-to-Text & Text-to-Speech | MFCC-CNN + Whisper STT + SpeechT5 | Google Speech Commands | [Notebook](LAB10/Audio_STT_TTS.ipynb) | [Dataset](LAB10/dataset/) | [Lab 10 README](LAB10/README.md) |

---

## 🛠️ Tech Stack & Frameworks

- **Core Deep Learning Frameworks:** TensorFlow 2.x, Keras, PyTorch, TorchVision
- **NLP & Transformers:** Hugging Face `transformers`, `datasets`, `tokenizers`, `timm`
- **Speech & Audio Processing:** `librosa`, `soundfile`, `gTTS`, `openai-whisper`
- **Data Science & Numerical Computing:** NumPy, Pandas, Scikit-Learn, SciPy
- **Data Visualization:** Matplotlib, Seaborn

---

## 📁 Repository Directory Structure

```
DeepLearningLab/
├── README.md                                  # Repository overview and lab navigation index
├── DL_Assignment Submission Format.docx       # Standard VIT Pune practical format
│
├── LAB1/                                      # Lab 1: TensorFlow/Keras & Fashion-MNIST
│   ├── dataset/
│   │   ├── fashion_mnist_sample.csv
│   │   └── README.md
│   ├── DL_LAB1.docx
│   ├── Tensorflow&Keras.ipynb
│   └── README.md
│
├── LAB2/                                      # Lab 2: Multilayer Perceptron & Iris
│   ├── dataset/
│   │   ├── iris.csv
│   │   └── README.md
│   ├── DL_LAB2.docx
│   ├── MLP_Iris.ipynb
│   └── README.md
│
├── LAB3/                                      # Lab 3: Backprop, Learning Rates & Epochs
│   ├── dataset/
│   │   ├── breast_cancer_sample.csv
│   │   └── README.md
│   ├── DL_LAB3.docx
│   ├── BackProp.ipynb
│   └── README.md
│
├── LAB4/                                      # Lab 4: LSTM Time-Series Forecasting
│   ├── dataset/
│   │   ├── aapl_stock_data.csv
│   │   └── README.md
│   ├── DL_LAB4.docx
│   ├── LSTM_TimeSeries.ipynb
│   └── README.md
│
├── LAB5/                                      # Lab 5: RNN vs LSTM vs GRU
│   ├── dataset/
│   │   ├── imdb_sample.csv
│   │   └── README.md
│   ├── DL_LAB5.docx
│   ├── RNN_LSTM_GRU_Comparison.ipynb
│   └── README.md
│
├── LAB6/                                      # Lab 6: CNN for Plant Disease
│   ├── dataset/
│   │   ├── classes.csv
│   │   └── README.md
│   ├── Original Data/                         # 9,027 Grapevine leaf images (train/test)
│   ├── grapevine_disease_cnn.keras            # Persisted trained CNN model
│   ├── DL_LAB6.docx
│   ├── CNN.ipynb
│   └── README.md
│
├── LAB7/                                      # Lab 7: Transfer Learning & GPU Acceleration
│   ├── dataset/
│   │   ├── cifar10_classes.csv
│   │   └── README.md
│   ├── DL_LAB7.docx
│   ├── TRNSF_LRNG-GPU-acc.ipynb
│   └── README.md
│
├── LAB8/                                      # Lab 8: Pre-trained BERT Classification
│   ├── dataset/
│   │   ├── ag_news_sample.csv
│   │   └── README.md
│   ├── DL_LAB8.docx
│   ├── BERT_TextClassification.ipynb
│   └── README.md
│
├── LAB9/                                      # Lab 9: Vision Transformer (ViT) vs CNN
│   ├── dataset/
│   │   ├── cifar10_classes.csv
│   │   └── README.md
│   ├── DL_LAB9.docx
│   ├── ViT_vs_CNN.ipynb
│   └── README.md
│
└── LAB10/                                     # Lab 10: Audio STT & TTS Pipeline
    ├── dataset/
    │   ├── audio_commands_sample.csv
    │   └── README.md
    ├── DL_LAB10.docx
    ├── Audio_STT_TTS.ipynb
    └── README.md
```

---

## ⚡ Quick Start & Setup Instructions

### 1. Clone or Open Workspace
```bash
git clone <repository_url>
cd DeepLearningLab
```

### 2. Environment Setup (Recommended Python 3.10+)
```bash
# Create virtual environment
python -m venv dl_env

# Activate on Windows:
dl_env\Scripts\activate

# Activate on macOS/Linux:
source dl_env/bin/activate
```

### 3. Install Common Dependencies
```bash
pip install tensorflow torch torchvision torchaudio transformers datasets timm \
            scikit-learn pandas numpy matplotlib seaborn yfinance librosa \
            soundfile gTTS openai-whisper jupyter
```

### 4. Running a Specific Lab
Navigate to the desired lab directory and launch Jupyter:
```bash
cd LAB6
jupyter notebook CNN.ipynb
```
Or open any `.ipynb` file in **Visual Studio Code** or **Google Colab** (recommended for GPU-intensive labs like Lab 6, 7, 8, 9, and 10).
