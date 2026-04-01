# Caps large classes in the SkinDS dataset to create a more balanced subset for training.
import pandas as pd
from pathlib import Path

INPUT_CSV = Path("datasets/SkinDS/processed/labels_clean.csv")

CAPS = {
    "Melanocytic nevi": 5500,
    "Melanoma": 2200,
    "Monkeypox": 2200,
    "Basal cell carcinoma": 1800,
    "Benign keratosis-like lesions": 1500,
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
    df_capped.to_csv(INPUT_CSV, index=False)

    print(f"\nAfter capping: {len(df_capped)} images")
    print(df_capped["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
