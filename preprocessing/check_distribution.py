from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DATASET_DIRS = {
    "isic2019": "ISIC2019",
    "ham10000": "HAM10000",
    "skinds": "SkinDS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check class distribution and split integrity for dataset CSV splits."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="ISIC2019",
        help="Dataset name: ISIC2019, HAM10000, or SkinDS.",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=None,
        help="Optional explicit path to train split CSV.",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=None,
        help="Optional explicit path to validation split CSV.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help="Optional explicit path to test split CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for distribution report files.",
    )
    return parser.parse_args()


def normalize_dataset_key(dataset: str) -> str:
    key = dataset.strip().lower()
    # Allow typical naming variants.
    if key in {"skinds", "skin_ds", "skin-ds", "skin ds"}:
        return "skinds"
    return key


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, str]:
    dataset_key = normalize_dataset_key(args.dataset)
    if dataset_key not in DATASET_DIRS:
        valid = ", ".join(DATASET_DIRS.values())
        raise ValueError(f"Unsupported dataset '{args.dataset}'. Choose one of: {valid}")

    dataset_dir = DATASET_DIRS[dataset_key]
    default_splits_dir = Path("datasets") / dataset_dir / "splits"

    train_csv = args.train_csv or (default_splits_dir / "train.csv")
    val_csv = args.val_csv or (default_splits_dir / "val.csv")
    test_csv = args.test_csv or (default_splits_dir / "test.csv")
    out_dir = args.out_dir or default_splits_dir
    return train_csv, val_csv, test_csv, out_dir, dataset_dir


def read_split(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{split_name} split file not found: {path.as_posix()}")
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(
            f"{split_name} split is missing 'label' column: {path.as_posix()}"
        )
    return df


def distribution_table(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    labels = sorted(
        set(train_df["label"].astype(str))
        | set(val_df["label"].astype(str))
        | set(test_df["label"].astype(str))
    )

    train_n = len(train_df)
    val_n = len(val_df)
    test_n = len(test_df)
    total_n = train_n + val_n + test_n

    rows: list[dict] = []
    for label in labels:
        train_count = int((train_df["label"] == label).sum())
        val_count = int((val_df["label"] == label).sum())
        test_count = int((test_df["label"] == label).sum())
        total_count = train_count + val_count + test_count

        rows.append(
            {
                "label": label,
                "train_count": train_count,
                "train_pct": (train_count / train_n * 100) if train_n else 0.0,
                "val_count": val_count,
                "val_pct": (val_count / val_n * 100) if val_n else 0.0,
                "test_count": test_count,
                "test_pct": (test_count / test_n * 100) if test_n else 0.0,
                "total_count": total_count,
                "total_pct": (total_count / total_n * 100) if total_n else 0.0,
            }
        )

    return pd.DataFrame(rows)


def get_integrity_summary(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> list[str]:
    lines: list[str] = []
    lines.append(f"train_rows={len(train_df)}")
    lines.append(f"val_rows={len(val_df)}")
    lines.append(f"test_rows={len(test_df)}")
    lines.append(f"total_rows={len(train_df) + len(val_df) + len(test_df)}")

    if all("image_id" in df.columns for df in (train_df, val_df, test_df)):
        train_ids = set(train_df["image_id"])
        val_ids = set(val_df["image_id"])
        test_ids = set(test_df["image_id"])

        lines.append(
            f"train_duplicate_image_id={int(train_df.duplicated(subset=['image_id']).sum())}"
        )
        lines.append(
            f"val_duplicate_image_id={int(val_df.duplicated(subset=['image_id']).sum())}"
        )
        lines.append(
            f"test_duplicate_image_id={int(test_df.duplicated(subset=['image_id']).sum())}"
        )
        lines.append(f"overlap_train_val={len(train_ids & val_ids)}")
        lines.append(f"overlap_train_test={len(train_ids & test_ids)}")
        lines.append(f"overlap_val_test={len(val_ids & test_ids)}")
    else:
        lines.append("image_id_check=skipped (column missing in one or more splits)")

    return lines


def print_distribution(split_name: str, df: pd.DataFrame) -> None:
    print(f"{split_name}: {len(df)}")
    counts = df["label"].value_counts().sort_index()
    for label, count in counts.items():
        pct = (count / len(df)) * 100 if len(df) else 0.0
        print(f"  - {label}: {count} ({pct:.2f}%)")


def main() -> None:
    args = parse_args()
    train_csv, val_csv, test_csv, out_dir, dataset_dir = resolve_paths(args)

    train_df = read_split(train_csv, "train")
    val_df = read_split(val_csv, "val")
    test_df = read_split(test_csv, "test")

    report_df = distribution_table(train_df, val_df, test_df)
    integrity_lines = get_integrity_summary(train_df, val_df, test_df)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_csv = out_dir / "distribution_report.csv"
    summary_txt = out_dir / "distribution_summary.txt"
    report_df.to_csv(report_csv, index=False)
    summary_txt.write_text("\n".join(integrity_lines) + "\n", encoding="utf-8")

    print("Distribution check complete")
    print(f"- dataset={dataset_dir}")
    print(f"- train_csv={train_csv.as_posix()}")
    print(f"- val_csv={val_csv.as_posix()}")
    print(f"- test_csv={test_csv.as_posix()}")
    print_distribution("train", train_df)
    print_distribution("val", val_df)
    print_distribution("test", test_df)
    print("- Integrity summary")
    for line in integrity_lines:
        print(f"  - {line}")
    print(f"- report_csv={report_csv.as_posix()}")
    print(f"- summary_txt={summary_txt.as_posix()}")


if __name__ == "__main__":
    main()
