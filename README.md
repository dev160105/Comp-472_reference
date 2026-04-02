# Deep Learning for Dermatological Diagnosis
### A Multi-Dataset Analysis (COMP472 - Winter 2026)

## Table of Contents
- Overview
- Objectives
- Datasets
- Repository Structure
- Per-Dataset Workflow
- Methodology
- Model Architectures
- Evaluation
- Computing Environment

## Overview
Dermatological diagnosis is difficult because many skin conditions look similar. This project builds a deep-learning system that classifies 27 skin lesion types, rather than only cancer vs. non-cancer. We study how performance changes as dataset complexity grows and how to balance accuracy against computational cost.

## Objectives
- Achieve accurate multi-class classification of skin lesions across three datasets (total ~46,500 images).
- Compare model performance as class diversity and dataset size increase; target accuracy is 90% or higher.
- Analyze trade-offs between diagnostic quality, training time, and model size.

## Datasets
Three public datasets are used to test generalization across increasing complexity:

| Dataset (subset) | Classes | Images (approx.) | Format / Typical Resolution |
| --- | --- | --- | --- |
| HAM10000 | 4 common skin cancer classes | 7k–8k | JPEG, ~600x450 |
| ISIC 2019 | 9 selected lesion classes | 9k–13.5k | JPEG, 600x450 to 1022x767 |
| Skin DS (Massive Skin Dataset) | 14 lesion classes | 23k–25k | JPEG, 224x224 to 1024x1024 |

Each dataset is processed independently to see how increasing class diversity and size affect results.

## Repository Structure
```text
COMP-472-Project-Group-R/
|-- README.md
|-- SCRIPTS_README.md                    # detailed runbook (download, preprocess, train, evaluate, transfer, balance)
|-- .gitignore
|-- datasets/
|   |-- README.md                         # dataset folder conventions and notes
|   |-- ISIC2019/                         # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       \-- splits/                       # train.csv, val.csv, test.csv
|   |-- HAM10000/                         # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       |-- final_split/                  # image folders for train/val/test per selected class
|       \-- splits/                       # train.csv, val.csv, test.csv
|   \-- SkinDS/                           # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       \-- splits/                       # train.csv, val.csv, test.csv
|-- preprocessing/
|   |-- README.md                         # preprocessing guide
|   |-- check_distribution.py             # split/class balance check (shared utility)
|   |-- ham10000/
|   |   |-- clean_data.py                 # HAM10000 cleaning/resizing pipeline
|   |   \-- split_data.py                 # HAM10000 split generation (proposal target classes)
|   |-- isic2019/
|   |   |-- clean_data.py                 # ISIC2019 cleaning/resizing pipeline
|   |   |-- split_data.py                 # ISIC2019 stratified split generator
|   |   \-- cap_data.py                   # optional class capping for balancing
|   \-- skinds/
|       |-- clean_data.py                 # SkinDS cleaning/resizing pipeline
|       |-- split_data.py                 # SkinDS stratified split generator
|       \-- cap_data.py                   # optional class capping for balancing
|-- models/
|   |-- mobilenetv2.py                    # MobileNetV2 classifier builder
|   |-- resnet50.py                       # ResNet50 classifier builder
|   \-- vgg16.py                          # VGG16 classifier builder
|-- training/
|   |-- train.py                          # reusable training template (CSV splits + dynamic model loading)
|   |-- evaluate.py                       # evaluation + metrics + confusion matrix + ROC + Grad-CAM
|   |-- transfer_learning.py              # transfer-learning training (frozen / gradual unfreeze)
|   |-- tune_hyperparams.py               # grid search for lr, batch size, and weight decay
|   \-- compute_complexity.py             # parameter count and FLOPS reporting
\-- visualization/
    |-- gradcam.py                        # standalone Grad-CAM grid generation script
    \-- plots.py                          # aggregate result tables and plots across runs
```
## Methodology
- Unified PyTorch pipeline across all datasets.
- Preprocessing: resize to a fixed input size and normalize with ImageNet statistics.
- Training: online augmentation (rotation, flips, color jitter); stratified train/val/test splits; shared hyperparameters for fair comparison.
- Interpretability: Grad-CAM visualizations for selected predictions.

## Model Architectures
- ResNet-50 (deep residual, strong baseline)
- MobileNet-V2 (lightweight, efficient)
- VGG-16 (parameter-heavy baseline)

Each architecture is trained on every dataset (9 baseline runs) plus transfer-learning variants.

## Evaluation
- Metrics: Accuracy, Precision, Recall (Sensitivity), F1-score, ROC-AUC.
- Comparisons: baseline vs. optimized models; training from scratch vs. transfer learning; performance vs. computational cost.

## Computing Environment
- NVIDIA RTX 3070 and RTX 4050 GPUs (CUDA)
- Apple Silicon M3 using PyTorch MPS
