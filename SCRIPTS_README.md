# Results Scripts — tune_hyperparams, plots, gradcam

This document covers how to run the three scripts added in this branch.
All commands are run from the repository root.

---

## tune_hyperparams.py

Runs a grid search over learning rate, batch size, and weight decay for a given dataset and model.
Each combination is trained for a fixed number of epochs and ranked by best validation accuracy.

**Basic usage**
```
py training/tune_hyperparams.py --dataset-name HAM10000 --model-name resnet50
```

**Full options**
```
py training/tune_hyperparams.py \
  --dataset-name HAM10000 \
  --model-name resnet50 \
  --learning-rates 1e-2,1e-3,1e-4 \
  --batch-sizes 16,32,64 \
  --weight-decays 1e-4,1e-3 \
  --epochs 10 \
  --device cuda
```

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset-name` | required | Dataset folder under `datasets/` |
| `--model-name` | required | Model module under `models/` |
| `--learning-rates` | `1e-2,1e-3,1e-4` | Comma-separated LR values to try |
| `--batch-sizes` | `16,32,64` | Comma-separated batch sizes to try |
| `--weight-decays` | `1e-4,1e-3` | Comma-separated weight decay values to try |
| `--epochs` | `10` | Epochs per trial |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--seed` | `42` | Random seed |

**Outputs** saved to `results/<dataset>/<model>/tune_<timestamp>/`:
- `all_results.csv` — all trials ranked by best validation accuracy
- `tune_config.json` — the full config used
- `trial_<N>_lr<lr>_bs<bs>_wd<wd>/history.csv` — per-epoch history for each trial
- `trial_<N>_lr<lr>_bs<bs>_wd<wd>/result.json` — summary for that trial

---

## plots.py

Scans the entire `results/` directory for completed runs and generates summary plots and a results table.
Run this after training and evaluation are done.

**Basic usage**
```
py visualization/plots.py
```

**Full options**
```
py visualization/plots.py \
  --results-dir results \
  --output-dir results/summary
```

| Argument | Default | Description |
| --- | --- | --- |
| `--results-dir` | `results/` | Root directory to scan for runs |
| `--output-dir` | `results/summary/` | Where to save all generated files |

**Outputs** saved to `results/summary/`:
- `results_summary.csv` — table of all runs with accuracy, F1, precision, recall, ROC-AUC
- `accuracy_comparison.png` — bar chart comparing accuracy and macro F1 across all models
- `curves_<dataset>_<model>_<run>.png` — training/validation loss and accuracy curves per run
- `ablation_<dataset>_<model>.png` — bar chart of hyperparameter trial results (if tune was run)

---

## gradcam.py

Generates a Grad-CAM visualization grid for a trained model checkpoint.
Works with either a test CSV or a folder of images.

**Using a test CSV**
```
py visualization/gradcam.py \
  --checkpoint results/HAM10000/resnet50/<run>/checkpoints/best.pt \
  --model-name resnet50 \
  --test-csv datasets/HAM10000/splits/test.csv \
  --n-samples 16
```

**Using an image folder**
```
py visualization/gradcam.py \
  --checkpoint results/HAM10000/resnet50/<run>/checkpoints/best.pt \
  --model-name resnet50 \
  --image-dir datasets/HAM10000/processed/Melanoma \
  --n-samples 8
```

| Argument | Default | Description |
| --- | --- | --- |
| `--checkpoint` | required | Path to `best.pt` from a training run |
| `--model-name` | required | Model module under `models/` |
| `--test-csv` | — | CSV with `image_path` and `label` columns |
| `--image-dir` | — | Folder of `.jpg` / `.png` images (used if no CSV) |
| `--n-samples` | `16` | Number of images to include in the grid |
| `--output-dir` | checkpoint dir | Where to save the output grid |
| `--input-size` | `224` | Image resize resolution |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |

**Output**: `gradcam_grid.png` saved to the output directory.
Titles are green when the prediction matches the true label and red when it does not.
If no `--test-csv` is provided, labels are not shown.
