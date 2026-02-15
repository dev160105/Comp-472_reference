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
Dermatological diagnosis is difficult because many skin conditions look similar. This project builds a deep-learning system that classifies 22 skin lesion types, rather than only cancer vs. non-cancer. We study how performance changes as dataset complexity grows and how to balance accuracy against computational cost.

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
```
SkinLesion-CNN/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- datasets/
|   |-- README.md
|   |-- HAM10000/
|   |   |-- raw/
|   |   |-- processed/
|   |   \-- splits/
|   |-- ISIC2019/
|   |   |-- raw/
|   |   |-- processed/
|   |   \-- splits/
|   \-- SkinDS/
|       |-- raw/
|       |-- processed/
|       \-- splits/
|-- preprocessing/
|   |-- download_kaggle.py
|   |-- clean_data.py
|   |-- split_data.py
|   \-- check_distribution.py
|-- models/
|   |-- resnet50.py
|   |-- mobilenetv2.py
|   \-- vgg16.py
|-- training/
|   |-- train.py
|   |-- evaluate.py
|   |-- transfer_learning.py
|   \-- tune_hyperparams.py
|-- visualization/
|   |-- gradcam.py
|   \-- plots.py
\-- results/
    |-- HAM10000/{metrics,figures,checkpoints}
    |-- ISIC2019/{metrics,figures,checkpoints}
    \-- SkinDS/{metrics,figures,checkpoints}
```

- `configs/` – YAML configs per dataset for paths, input size, and augmentations.
- `datasets/` – per-dataset storage; `raw/`, `processed/`, and `splits/` stay out of version control.
- `preprocessing/` – scripts to download from Kaggle, clean data, stratify splits, and verify class balance (all accept `--dataset`).
- `models/` – CNN backbone definitions and classifier head tweaks for each architecture.
- `training/` – training, evaluation, transfer learning, and hyperparameter tuning entry points (all accept `--dataset` and optional `--config`).
- `visualization/` – Grad-CAM generation and performance plotting utilities (dataset-aware).
- `results/` – per-dataset metrics, figures, and trained checkpoints (large files typically excluded from git).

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
- Google Colab for reproducibility and shared runs
