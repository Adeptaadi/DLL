# CIFAR-10 Dataset for ViT vs CNN Benchmark

## Overview
This directory supports the architectural benchmarking of a standard Convolutional Neural Network (CNN) against a state-of-the-art pre-trained Vision Transformer (**ViT**) on the CIFAR-10 image classification task.

- **Dataset:** CIFAR-10 (Canadian Institute for Advanced Research)
- **Total Images:** 60,000 $32 \times 32$ RGB images
- **Number of Classes:** 10 mutually exclusive categories
- **Train/Test Partition:** 50,000 training images / 10,000 test images

## Class Index
| Class ID | Class Label | Type | Train Samples | Test Samples |
|:---:|:---|:---|:---:|:---:|
| `0` | `airplane` | Vehicle | 5,000 | 1,000 |
| `1` | `automobile` | Vehicle | 5,000 | 1,000 |
| `2` | `bird` | Animal | 5,000 | 1,000 |
| `3` | `cat` | Animal | 5,000 | 1,000 |
| `4` | `deer` | Animal | 5,000 | 1,000 |
| `5` | `dog` | Animal | 5,000 | 1,000 |
| `6` | `frog` | Animal | 5,000 | 1,000 |
| `7` | `horse` | Animal | 5,000 | 1,000 |
| `8` | `ship` | Vehicle | 5,000 | 1,000 |
| `9` | `truck` | Vehicle | 5,000 | 1,000 |

## Files in this Directory
- `cifar10_classes.csv`: Tabular metadata of classes, splits, and categories.
- `README.md`: Dataset guide and PyTorch loading script.

## Loading in Python via PyTorch / Torchvision
```python
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Standard transform for CNN
transform_cnn = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

# Standard transform for ViT (resize to 224x224 patch compatibility)
transform_vit = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cnn)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cnn)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=False)
```
