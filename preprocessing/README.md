# Preprocessing Guide

Each dataset is cleaned separately with its own script:

- `preprocessing/isic2019/clean_data.py`
- `preprocessing/ham10000/clean_data.py`
- `preprocessing/skinds/clean_data.py`

This guide focuses on ISIC2019.

## ISIC2019 Step-by-Step

Run all commands from repository root:

`c:\..\COMP-472-Project-Group-R`

### 1. Create a Kaggle account and download the dataset

1. Go to [https://www.kaggle.com](https://www.kaggle.com).
2. Sign up or log in.
3. Search for the ISIC 2019 training dataset.
4. Download the dataset ZIP file.

### 2. Put the ZIP in the raw folder


### 3. Extract the ZIP
After extraction, you should have:

- `datasets/ISIC2019/raw/archive/ISIC_2019_Training_GroundTruth.csv`
- `datasets/ISIC2019/raw/archive/ISIC_2019_Training_Metadata.csv`
- `datasets/ISIC2019/raw/archive/ISIC_2019_Training_Input/...jpg`

### 4. Install Python packages

If `pip` is not on PATH, use `py -m pip`:

```powershell
py -m pip install pandas pillow
```

If using macOS:
```bash
python3 -m pip install --upgrade pip
python3 -m pip install pandas pillow
```

### 5. Run ISIC cleaning

```powershell
py preprocessing/isic2019/clean_data.py --img-size 224
```

### 6. Verify outputs

```powershell
Get-ChildItem .\datasets\ISIC2019\processed -Directory
Get-ChildItem .\datasets\ISIC2019\processed -Recurse -File -Filter *.jpg | Measure-Object
Get-Content .\datasets\ISIC2019\processed\labels_clean.csv -TotalCount 5
```

Expected outputs:

- Resized images in class folders under `datasets/ISIC2019/processed/` (for example `MEL/`, `NV/`, `BCC/`)
- Clean label file in `datasets/ISIC2019/processed/labels_clean.csv`

### 7. If you rerun cleaning

Delete old processed files first to avoid mixing old and new runs. Then run the cleaner again.

### 8. Create stratified train/val/test splits

```powershell
py preprocessing/isic2019/split_data.py
```

This creates:

- `datasets/ISIC2019/splits/train.csv`
- `datasets/ISIC2019/splits/val.csv`
- `datasets/ISIC2019/splits/test.csv`

### 9. Check split distribution (shared script for all datasets)

```powershell
py preprocessing/check_distribution.py --dataset ISIC2019
```

For other datasets:

```powershell
py preprocessing/check_distribution.py --dataset HAM10000
py preprocessing/check_distribution.py --dataset SkinDS
```
