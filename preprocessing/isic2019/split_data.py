from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("image_id", "label", "image_path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create stratified train/val/test splits for ISIC2019."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("datasets/ISIC2019/processed/labels_clean.csv"),
        help="Path to cleaned labels CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("datasets/ISIC2019/splits"),
        help="Output directory for split CSV files.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def allocate_counts(
    n_rows: int, train_ratio: float, val_ratio: float, test_ratio: float
) -> tuple[int, int, int]:
    raw = [train_ratio * n_rows, val_ratio * n_rows, test_ratio * n_rows]
    counts = [math.floor(x) for x in raw]
    remainder = n_rows - sum(counts)

    fractional_order = sorted(range(3), key=lambda i: (raw[i] - counts[i]), reverse=True)
    for i in range(remainder):
        counts[fractional_order[i % 3]] += 1

    # Keep each split represented for small classes when possible.
    if n_rows >= 3:
        for i in range(3):
            if counts[i] == 0:
                donor = max(range(3), key=lambda j: counts[j])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[i] += 1

    return counts[0], counts[1], counts[2]


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    cleaned = df.dropna(subset=["image_id", "label", "image_path"]).copy()
    cleaned["image_id"] = cleaned["image_id"].astype(str).str.strip()
    cleaned["label"] = cleaned["label"].astype(str).str.strip()
    cleaned["image_path"] = cleaned["image_path"].astype(str).str.strip()
    cleaned = cleaned[cleaned["image_id"] != ""]
    cleaned = cleaned[cleaned["label"] != ""]
    cleaned = cleaned[cleaned["image_path"] != ""]
    cleaned = cleaned.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    return cleaned


def stratified_split(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for idx, (_, group) in enumerate(df.groupby("label", sort=True)):
        shuffled = group.sample(frac=1.0, random_state=seed + idx).reset_index(drop=True)
        n_train, n_val, n_test = allocate_counts(
            len(shuffled), train_ratio, val_ratio, test_ratio
        )

        train_end = n_train
        val_end = n_train + n_val

        train_parts.append(shuffled.iloc[:train_end])
        val_parts.append(shuffled.iloc[train_end:val_end])
        test_parts.append(shuffled.iloc[val_end : val_end + n_test])

    train_df = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    val_df = (
        pd.concat(val_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    test_df = (
        pd.concat(test_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return train_df, val_df, test_df


def print_distribution(name: str, df: pd.DataFrame) -> None:
    print(f"{name}: {len(df)}")
    if len(df) == 0:
        return
    counts = df["label"].value_counts().sort_index()
    for label, count in counts.items():
        pct = (count / len(df)) * 100
        print(f"  - {label}: {count} ({pct:.2f}%)")


def main() -> None:
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError("train-ratio + val-ratio + test-ratio must sum to 1.0")

    df = pd.read_csv(args.input_csv)
    df = validate_input(df)

    train_df, val_df, test_df = stratified_split(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.csv"
    val_path = args.out_dir / "val.csv"
    test_path = args.out_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Split creation complete")
    print(f"- input={args.input_csv.as_posix()}")
    print(f"- output_dir={args.out_dir.as_posix()}")
    print(f"- total={len(df)}")
    print_distribution("train", train_df)
    print_distribution("val", val_df)
    print_distribution("test", test_df)
    print(
        f"- files={train_path.as_posix()}, {val_path.as_posix()}, {test_path.as_posix()}"
    )


if __name__ == "__main__":
    main()

