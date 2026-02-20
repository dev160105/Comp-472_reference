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
|-- .gitignore
|-- datasets/
|   |-- README.md
|   \-- ISIC2019/                         # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       \-- splits/                       # train.csv, val.csv, test.csv
|   \-- HAM10000/                         # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       \-- splits/                       # train.csv, val.csv, test.csv
|   \-- SKINDS/                           # local data workspace (not tracked in git)
|       |-- raw/                          # Kaggle files + metadata CSVs after extraction
|       |-- processed/                    # cleaned/resized images by class + labels_clean.csv
|       \-- splits/                       # train.csv, val.csv, test.csv
|-- preprocessing/
|   |-- README.md                         # Provides a detailed instruction on how to clean the datasets
|   |-- check_distribution.py             # split/class balance check (shared utility)
|   |-- ham10000/
|   |   \-- clean_data.py                 # dataset-specific cleaner (currently placeholder)
|   |-- isic2019/
|   |   |-- clean_data.py                 # active ISIC2019 cleaning pipeline
|   |   \-- split_data.py                 # active ISIC2019 stratified split generator
|   \-- skinds/
|       \-- clean_data.py                 # dataset-specific cleaner (currently placeholder)
|-- models/
|   |-- mobilenetv2.py                    # architecture module (currently placeholder)
|   |-- resnet50.py                       # architecture module (currently placeholder)
|   \-- vgg16.py                          # architecture module (currently placeholder)
|-- training/
|   |-- train.py                          # reusable training template (CSV splits + dynamic model loading)
|   |-- evaluate.py                       # evaluation entry point (currently placeholder)
|   |-- transfer_learning.py              # transfer-learning entry point (currently placeholder)
|   \-- tune_hyperparams.py               # hyperparameter tuning entry point (currently placeholder)
\-- visualization/
    |-- gradcam.py                        # interpretability utility (currently placeholder)
    \-- plots.py                          # plotting utility (currently placeholder)
```

- `datasets/`
  - Stores raw, processed, and split files locally.
  - These folders are intentionally excluded from git by `.gitignore`.
  - Right now the populated dataset directory is `datasets/ISIC2019/`.
- `preprocessing/`
  - Contains dataset preparation scripts and is the main runnable part of the repo at this stage.
  - `preprocessing/isic2019/clean_data.py` prepares class-organized images and `labels_clean.csv`.
  - `preprocessing/isic2019/split_data.py` generates stratified `train/val/test` CSV files.
  - `preprocessing/check_distribution.py`  validates class balance in generated splits.
- `models/`, `training/`, `visualization/`
  - Present as project modules and entry points for the full pipeline.

## Methodology
- Unified PyTorch pipeline across all datasets.
- Preprocessing: resize to a fixed input size and normalize with ImageNet statistics.
- Training: online augmentation (rotation, flips, color jitter); stratified train/val/test splits; shared hyperparameters for fair comparison.
- Interpretability: Grad-CAM visualizations for selected predictions.

## Train the Datasets
Use this command from repository root:

```powershell
py training/train.py --dataset-name ISIC2019 --model-name resnet50 --epochs 20 --batch-size 32 --use-pretrained
```

Arguments used above:
- `--dataset-name ISIC2019`: reads `datasets/ISIC2019/splits/train.csv` and `val.csv`.
- `--model-name resnet50`: loads `models/resnet50.py`.
- `--epochs 20`: number of training epochs.
- `--batch-size 32`: samples per batch.
- `--use-pretrained`: requests pretrained weights if model builder supports it.

Important before running:
- Dataset preprocessing must already be done (`processed/` + `splits/` files exist).
- Model module must implement one builder function in `models/<model>.py`:
  - `build_model(...)` or `create_model(...)` or `get_model(...)`
  - function must return a `torch.nn.Module`.
- Results are saved to `results/<dataset>/<model>/<run_name>/`.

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
