# Caps large classes in the ISIC2019 dataset to create a more balanced subset for training.
import pandas as pd
from pathlib import Path

INPUT_CSV = Path("datasets/ISIC2019/processed/labels_clean.csv")

# Cap large classes to bring total to ~11000
# Small classes kept as-is
CAPS = {
    "NV": 3000,
    "MEL": 2000,
    "BCC": 2000,
    "BKL": 1800,
}


def main():
    df = pd.read_csv(INPUT_CSV)
    print(f"Before capping: {len(df)} images")
    print(df["label"].value_counts().sort_index())

    parts = []
    for label, group in df.groupby("label"):
        if label in CAPS:
            parts.append(group.sample(
                n=min(CAPS[label], len(group)), random_state=42))
        else:
            parts.append(group)

    df_capped = pd.concat(parts).reset_index(drop=True)

    # Overwrite the labels_clean.csv
    df_capped.to_csv(INPUT_CSV, index=False)

    print(f"\nAfter capping: {len(df_capped)} images")
    print(df_capped["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
