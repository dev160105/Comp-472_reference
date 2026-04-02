# Full Pipeline Guide (Download -> Preprocess -> Train -> Evaluate)

This section gives a complete, practical workflow for all project datasets and models.
All commands are run from the repository root:

## Prerequisites

Install dependencies once (inside your virtual environment if you use one):

```powershell
py -m pip install --upgrade pip
py -m pip install torch torchvision pandas pillow scikit-learn matplotlib numpy
```

Available model names in this repo:
- `resnet50`
- `mobilenetv2`
- `vgg16`

Supported device values for training/evaluation scripts:
- `auto` (default, picks CUDA then MPS then CPU)
- `cuda`
- `mps`
- `cpu`

---

## 1. Where to Download Each Dataset

Add your links later in the placeholders below.

| Dataset | Download Link Placeholder | Notes |
| --- | --- | --- |
| HAM10000 | [Kaggle - Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | You need metadata CSV + images. |
| ISIC2019 | [Kaggle - ISIC 2019](https://www.kaggle.com/datasets/andrewmvd/isic-2019/data) | You need `ISIC_2019_Training_GroundTruth.csv`, `ISIC_2019_Training_Metadata.csv`, and training images. |
| SkinDS | [Kaggle - SkinDS](https://www.kaggle.com/datasets/ahmedxc4/skin-ds/data) | Download the image dataset archive with class folders. |

---

## 2. Where to Place Each Dataset

Create these folders first:

```powershell
New-Item -ItemType Directory -Force datasets\HAM10000\raw | Out-Null
New-Item -ItemType Directory -Force datasets\ISIC2019\raw | Out-Null
New-Item -ItemType Directory -Force datasets\SkinDs\raw | Out-Null
```

Expected placement:

### HAM10000
Place files under:

`datasets/HAM10000/raw/`

Accepted by cleaner:
- Metadata format (recommended): `HAM10000_metadata.csv` + images (can be nested).
- Split-folder format: `raw/train/<class>/*.jpg`, `raw/val/<class>/*.jpg`, `raw/test/<class>/*.jpg`.

### ISIC2019
Place files under:

`datasets/ISIC2019/raw/`

Cleaner accepts both:
- `datasets/ISIC2019/raw/archive/...`
- `datasets/ISIC2019/raw/...`

As long as these are present:
- `ISIC_2019_Training_GroundTruth.csv`
- `ISIC_2019_Training_Metadata.csv`
- `ISIC_2019_Training_Input/*.jpg`

### SkinDS
Place files under:

`datasets/SkinDs/raw/`

The cleaner scans recursively for `.jpg` files and uses each image's parent folder as the class label.
After cleaning, rename `SkinDs` to `SkinDS` for the downstream scripts.

---

## 3. How to Preprocess Each Dataset

### 3.1 HAM10000 preprocessing

```powershell
py preprocessing/ham10000/clean_data.py
py preprocessing/ham10000/split_data.py
py preprocessing/check_distribution.py --dataset HAM10000
```

What happens:
- `clean_data.py` resizes to `224x224`, builds `datasets/HAM10000/processed/`, and writes `labels_clean.csv`.
- `split_data.py` keeps the 4 proposal classes and creates:
  - `datasets/HAM10000/final_split/{train,val,test}/...`
  - `datasets/HAM10000/splits/{train.csv,val.csv,test.csv}`

### 3.2 ISIC2019 preprocessing

```powershell
py preprocessing/isic2019/clean_data.py --raw-dir datasets/ISIC2019/raw --out-dir datasets/ISIC2019/processed --img-size 224 --jpeg-quality 95
py preprocessing/isic2019/split_data.py --input-csv datasets/ISIC2019/processed/labels_clean.csv --out-dir datasets/ISIC2019/splits --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
py preprocessing/check_distribution.py --dataset ISIC2019
```

`clean_data.py` parameters:

| Argument | Default | Description |
| --- | --- | --- |
| `--raw-dir` | `datasets/ISIC2019/raw` | Folder containing raw ISIC files. |
| `--out-dir` | `datasets/ISIC2019/processed` | Output folder for resized class-organized images + labels CSV. |
| `--img-size` | `224` | Export size (`img-size x img-size`). |
| `--keep-unk` | off | Include `UNK` label rows if set. |
| `--jpeg-quality` | `95` | JPEG export quality. |

`split_data.py` parameters:

| Argument | Default | Description |
| --- | --- | --- |
| `--input-csv` | `datasets/ISIC2019/processed/labels_clean.csv` | Cleaned input labels CSV. |
| `--out-dir` | `datasets/ISIC2019/splits` | Output folder for split CSVs. |
| `--train-ratio` | `0.70` | Train proportion. |
| `--val-ratio` | `0.15` | Validation proportion. |
| `--test-ratio` | `0.15` | Test proportion. |
| `--seed` | `42` | Shuffle seed for reproducibility. |

### 3.3 SkinDS preprocessing

```powershell
py preprocessing/skinds/clean_data.py
```

Important note about folder name consistency:
- The current cleaner writes to `datasets/SkinDs/...` (lowercase `s` in `Ds`).
- The rest of the pipeline defaults to `datasets/SkinDS/...`.

If needed, normalize once:

```powershell
if (Test-Path datasets\SkinDs -and -not (Test-Path datasets\SkinDS)) { Rename-Item datasets\SkinDs SkinDS }
```

Then split and check distribution:

```powershell
py preprocessing/skinds/split_data.py --input-csv datasets/SkinDS/processed/labels_clean.csv --out-dir datasets/SkinDS/splits --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
py preprocessing/check_distribution.py --dataset SkinDS
```

---

## 4. How to Train Each Dataset for Each Model

Baseline training script:
- `training/train.py`

Use this command template:

```powershell
py training/train.py --dataset-name <DATASET> --model-name <MODEL> --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --num-workers 4 --seed 42 --device auto --use-pretrained --run-name <RUN_NAME>
```

### Full baseline matrix (all 3 datasets x all 3 models)

```powershell
py training/train.py --dataset-name HAM10000 --model-name resnet50    --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_HAM10000_resnet50
py training/train.py --dataset-name HAM10000 --model-name mobilenetv2 --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_HAM10000_mobilenetv2
py training/train.py --dataset-name HAM10000 --model-name vgg16       --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_HAM10000_vgg16

py training/train.py --dataset-name ISIC2019 --model-name resnet50    --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_ISIC2019_resnet50
py training/train.py --dataset-name ISIC2019 --model-name mobilenetv2 --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_ISIC2019_mobilenetv2
py training/train.py --dataset-name ISIC2019 --model-name vgg16       --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_ISIC2019_vgg16

py training/train.py --dataset-name SkinDS --model-name resnet50    --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_SkinDS_resnet50
py training/train.py --dataset-name SkinDS --model-name mobilenetv2 --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_SkinDS_mobilenetv2
py training/train.py --dataset-name SkinDS --model-name vgg16       --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --input-size 224 --device auto --use-pretrained --run-name baseline_SkinDS_vgg16
```

`train.py` parameters:

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset-name` | required | Dataset folder under `datasets/` (for example `HAM10000`, `ISIC2019`, `SkinDS`). |
| `--model-name` | required | Model module under `models/` (`resnet50`, `mobilenetv2`, `vgg16`). |
| `--run-name` | timestamp | Custom run id. If omitted, a timestamp run folder is used. |
| `--train-csv` | auto | Optional explicit path to train split CSV. |
| `--val-csv` | auto | Optional explicit path to validation split CSV. |
| `--batch-size` | `32` | Samples per step. Larger is faster but uses more GPU/CPU memory. |
| `--epochs` | `20` | Maximum number of epochs to run. |
| `--learning-rate` | `1e-3` | Optimizer step size. Higher learns faster but may be unstable. |
| `--weight-decay` | `1e-4` | L2 regularization strength to reduce overfitting. |
| `--input-size` | `224` | Resize target during data loading. |
| `--num-workers` | `4` | DataLoader worker processes. |
| `--seed` | `42` | Random seed for reproducibility. |
| `--device` | `auto` | Device selection (`auto`, `cpu`, `cuda`, `mps`). |
| `--use-pretrained` | off | If set, requests ImageNet pretrained weights from the model builder. |
| `--balance` | off | Enables weighted loss + weighted random sampling for class imbalance. |
| `--patience` | `5` | Early stopping after this many epochs without val accuracy improvement. |
| `--resume` | none | Path to a checkpoint (`.pt`) to resume from. |

### 4.1 Where to find training results

Training outputs are saved here:

`results/<dataset>/<model>/<run_name>/`

Inside each run:
- `checkpoints/best.pt`
- `checkpoints/last.pt`
- `checkpoints/interrupted.pt` (only if manually stopped with Ctrl+C)
- `metrics/train_config.json`
- `metrics/class_to_index.json`
- `metrics/training_history.csv`
- `metrics/training_curves.png`

---

## 5. How to Evaluate the Results

Evaluation script:
- `training/evaluate.py`

Template:

```powershell
py training/evaluate.py --checkpoint results/<dataset>/<model>/<run>/checkpoints/best.pt --test-csv datasets/<dataset>/splits/test.csv --model-name <model> --batch-size 32 --num-workers 4 --input-size 224 --gradcam-samples 8 --device auto
```

Example:

```powershell
py training/evaluate.py --checkpoint results/ISIC2019/resnet50/baseline_ISIC2019_resnet50/checkpoints/best.pt --test-csv datasets/ISIC2019/splits/test.csv --model-name resnet50 --batch-size 32 --num-workers 4 --input-size 224 --gradcam-samples 8 --device auto
```

`evaluate.py` parameters:

| Argument | Default | Description |
| --- | --- | --- |
| `--checkpoint` | required | Path to trained checkpoint (`best.pt` usually). |
| `--test-csv` | required | Test split CSV (`image_path` and `label` columns). |
| `--model-name` | required | Model module name under `models/`. |
| `--output-dir` | `<checkpoint_run>/eval` | Optional custom evaluation output directory. |
| `--input-size` | `224` | Resize target before inference. |
| `--batch-size` | `32` | Evaluation batch size. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--device` | `auto` | Device selection (`auto`, `cpu`, `cuda`, `mps`). |
| `--gradcam-samples` | `8` | Number of Grad-CAM samples to render (`0` disables Grad-CAM image output). |

### 5.1 Where to find evaluation results

By default, outputs are saved to:

`results/<dataset>/<model>/<run>/eval/`

Files generated:
- `metrics.json`
- `confusion_matrix.png`
- `roc_curves.png`
- `gradcam_grid.png` (if `--gradcam-samples > 0`)

---

## 6. How to Do Transfer Learning, Find Results, and Evaluate

Transfer learning script:
- `training/transfer_learning.py`

This script loads pretrained backbone weights and supports:
- `--backbone-mode frozen`: train classifier head while backbone stays frozen.
- `--backbone-mode gradual`: progressively unfreeze backbone stages at milestone epochs.

Frozen backbone example:

```powershell
py training/transfer_learning.py --dataset-name ISIC2019 --model-name resnet50 --backbone-mode frozen --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --patience 5 --device auto --run-name tl_frozen_ISIC2019_resnet50
```

Gradual unfreezing example:

```powershell
py training/transfer_learning.py --dataset-name ISIC2019 --model-name resnet50 --backbone-mode gradual --gradual-milestones 5,10 --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --patience 5 --device auto --run-name tl_gradual_ISIC2019_resnet50
```

`transfer_learning.py` parameters:

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset-name` | required | Dataset folder under `datasets/`. |
| `--model-name` | required | Model module under `models/`. |
| `--run-name` | timestamp | Custom run id. |
| `--train-csv` | auto | Optional explicit train split CSV. |
| `--val-csv` | auto | Optional explicit validation split CSV. |
| `--backbone-mode` | `frozen` | `frozen` or `gradual`. |
| `--gradual-milestones` | `5,10` | Epoch milestones for staged unfreezing when mode is `gradual`. |
| `--batch-size` | `32` | Samples per batch. |
| `--epochs` | `20` | Max epochs. |
| `--learning-rate` | `1e-3` | Optimizer learning rate. |
| `--weight-decay` | `1e-4` | L2 regularization. |
| `--input-size` | `224` | Resize target. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--seed` | `42` | Random seed. |
| `--device` | `auto` | Device selection. |
| `--patience` | `5` | Early stopping patience. |
| `--resume` | none | Resume from checkpoint path. |

Transfer learning output location:

`results/<dataset>/<model>/pretrained/<run_name>/`

Evaluate transfer-learning runs exactly like baseline runs:

```powershell
py training/evaluate.py --checkpoint results/ISIC2019/resnet50/pretrained/tl_frozen_ISIC2019_resnet50/checkpoints/best.pt --test-csv datasets/ISIC2019/splits/test.csv --model-name resnet50 --device auto
```

Evaluation files are saved in:

`results/<dataset>/<model>/pretrained/<run_name>/eval/`

---

## 7. How to Do Balanced Training, Find Results, and Evaluate

There are two balancing approaches in this repo.

### 7.1 Balanced training at training time (recommended first)

Use `--balance` in `training/train.py`.
This enables:
- class-weighted cross-entropy loss
- `WeightedRandomSampler` for balanced sampling per epoch

Example:

```powershell
py training/train.py --dataset-name ISIC2019 --model-name resnet50 --epochs 20 --batch-size 32 --learning-rate 1e-3 --weight-decay 1e-4 --use-pretrained --balance --run-name balanced_ISIC2019_resnet50 --device auto
```

Where results are saved:

`results/<dataset>/<model>/<run_name>/`

How to evaluate balanced runs:

```powershell
py training/evaluate.py --checkpoint results/ISIC2019/resnet50/balanced_ISIC2019_resnet50/checkpoints/best.pt --test-csv datasets/ISIC2019/splits/test.csv --model-name resnet50 --device auto
```

Evaluation output location:

`results/<dataset>/<model>/<run_name>/eval/`

### 7.2 Balanced data capping before training (ISIC2019 and SkinDS)

Scripts:
- `preprocessing/isic2019/cap_data.py`
- `preprocessing/skinds/cap_data.py`

Important:
- These scripts overwrite `processed/labels_clean.csv` with capped class counts.
- Back up your original labels CSV first if needed.

Example backup + cap + split:

```powershell
Copy-Item datasets\ISIC2019\processed\labels_clean.csv datasets\ISIC2019\processed\labels_clean_before_cap.csv
py preprocessing/isic2019/cap_data.py
py preprocessing/isic2019/split_data.py --input-csv datasets/ISIC2019/processed/labels_clean.csv --out-dir datasets/ISIC2019/splits --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42

Copy-Item datasets\SkinDS\processed\labels_clean.csv datasets\SkinDS\processed\labels_clean_before_cap.csv
py preprocessing/skinds/cap_data.py
py preprocessing/skinds/split_data.py --input-csv datasets/SkinDS/processed/labels_clean.csv --out-dir datasets/SkinDS/splits --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```

After capping, train and evaluate exactly as in Sections 4 and 5.

---

## 8.  Results Scripts - tune_hyperparams, plots, gradcam

This document section covers how to run the three result/analysis scripts.
All commands are run from the repository root.

---

### 8.1 tune_hyperparams.py

Runs a grid search over learning rate, batch size, and weight decay for a given dataset and model.
Each combination is trained for a fixed number of epochs and ranked by best validation accuracy.

Basic usage:

```powershell
py training/tune_hyperparams.py --dataset-name HAM10000 --model-name resnet50
```

Full example:

```powershell
py training/tune_hyperparams.py --dataset-name HAM10000 --model-name resnet50 --learning-rates 1e-2,1e-3,1e-4 --batch-sizes 16,32,64 --weight-decays 1e-4,1e-3 --epochs 10 --input-size 224 --num-workers 4 --device cuda --seed 42
```

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset-name` | required | Dataset folder under `datasets/`. |
| `--model-name` | required | Model module under `models/`. |
| `--train-csv` | auto | Optional explicit train split CSV path. |
| `--val-csv` | auto | Optional explicit validation split CSV path. |
| `--epochs` | `10` | Epochs per trial. |
| `--input-size` | `224` | Image resize resolution. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--seed` | `42` | Random seed. |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps`. |
| `--learning-rates` | `1e-2,1e-3,1e-4` | Comma-separated learning rates to try. |
| `--batch-sizes` | `16,32,64` | Comma-separated batch sizes to try. |
| `--weight-decays` | `1e-4,1e-3` | Comma-separated weight decay values to try. |
| `--balance` | off | Enables weighted loss + weighted sampler per trial. |

Outputs saved to `results/<dataset>/<model>/tune_<timestamp>/`:
- `all_results.csv` - all trials ranked by best validation accuracy
- `tune_config.json` - tuning config
- `trial_<N>_lr<lr>_bs<bs>_wd<wd>/history.csv` - per-epoch history
- `trial_<N>_lr<lr>_bs<bs>_wd<wd>/result.json` - trial summary

---

### 8.2 plots.py

Scans `results/` for completed runs and generates summary plots and a result table.
Run this after training and evaluation are done.

Basic usage:

```powershell
py visualization/plots.py
```

Full options:

```powershell
py visualization/plots.py --results-dir results --output-dir results/summary
```

| Argument | Default | Description |
| --- | --- | --- |
| `--results-dir` | `results/` | Root directory to scan for runs. |
| `--output-dir` | `results/summary/` | Where to save generated files. |

Outputs saved to `results/summary/`:
- `results_summary.csv` - run table with accuracy, F1, precision, recall, ROC-AUC
- `accuracy_comparison.png` - bar chart for accuracy and macro F1
- `curves_<dataset>_<model>_<run>.png` - train/val loss and accuracy curves
- `ablation_<dataset>_<model>.png` - tuning ablation charts (if tuning results exist)

---

### 8.3 gradcam.py

Generates a Grad-CAM visualization grid for a trained checkpoint.
Works with either a test CSV or a folder of images.

Using a test CSV:

```powershell
py visualization/gradcam.py --checkpoint results/HAM10000/resnet50/<run>/checkpoints/best.pt --model-name resnet50 --test-csv datasets/HAM10000/splits/test.csv --n-samples 16
```

Using an image folder:

```powershell
py visualization/gradcam.py --checkpoint results/HAM10000/resnet50/<run>/checkpoints/best.pt --model-name resnet50 --image-dir datasets/HAM10000/processed/Melanoma --n-samples 8
```

| Argument | Default | Description |
| --- | --- | --- |
| `--checkpoint` | required | Path to `best.pt` from training. |
| `--model-name` | required | Model module under `models/`. |
| `--image-dir` | none | Folder of `.jpg/.jpeg/.png` images (used if no CSV). |
| `--test-csv` | none | CSV with `image_path` and optionally `label`. |
| `--output-dir` | `<checkpoint_run>/gradcam` | Output directory for the grid image. |
| `--n-samples` | `16` | Number of images in the output grid. |
| `--input-size` | `224` | Image resize resolution. |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps`. |

Output file:
- `gradcam_grid.png`

If labels are available from `--test-csv`, title text is green when prediction is correct and red when incorrect.
