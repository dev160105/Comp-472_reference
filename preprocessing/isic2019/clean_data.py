from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

CLASS_COLUMNS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and resize ISIC2019 dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("datasets/ISIC2019/raw"),
        help="Path to ISIC2019 raw folder.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("datasets/ISIC2019/processed"),
        help="Path to ISIC2019 processed folder.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Square image size to export.",
    )
    parser.add_argument(
        "--keep-unk",
        action="store_true",
        help="Keep rows labeled UNK.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for exported images.",
    )
    return parser.parse_args()


def resolve_archive_dir(raw_dir: Path) -> Path:
    candidates = [raw_dir, raw_dir / "archive"]
    for candidate in candidates:
        if (candidate / "ISIC_2019_Training_GroundTruth.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Expected ISIC_2019_Training_GroundTruth.csv under raw dir or raw/archive."
    )


def resolve_image_dir(archive_dir: Path) -> Path:
    candidates = [
        archive_dir / "ISIC_2019_Training_Input",
        archive_dir / "ISIC_2019_Training_Input" / "ISIC_2019_Training_Input",
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.jpg")):
            return candidate
    for candidate in candidates:
        if candidate.exists():
            nested_jpg = next(candidate.rglob("*.jpg"), None)
            if nested_jpg is not None:
                return nested_jpg.parent
    raise FileNotFoundError("Could not find ISIC_2019_Training_Input image folder.")


def main() -> None:
    args = parse_args()
    archive_dir = resolve_archive_dir(args.raw_dir)
    image_dir = resolve_image_dir(archive_dir)

    gt_path = archive_dir / "ISIC_2019_Training_GroundTruth.csv"
    meta_path = archive_dir / "ISIC_2019_Training_Metadata.csv"

    gt_df = pd.read_csv(gt_path)
    meta_df = pd.read_csv(meta_path)

    present_class_cols = [c for c in CLASS_COLUMNS if c in gt_df.columns]
    if not present_class_cols:
        raise ValueError("No class columns found in ISIC ground truth file.")

    gt_df = gt_df[gt_df[present_class_cols].sum(axis=1) == 1].copy()
    gt_df["label"] = gt_df[present_class_cols].idxmax(axis=1)
    gt_df = gt_df.rename(columns={"image": "image_id"})

    if not args.keep_unk:
        gt_df = gt_df[gt_df["label"] != "UNK"]

    merged = gt_df[["image_id", "label"]].merge(
        meta_df.rename(columns={"image": "image_id"}), on="image_id", how="left"
    )
    merged["src_path"] = merged["image_id"].map(
        lambda image_id: image_dir / f"{image_id}.jpg"
    )

    merged = merged.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    merged = merged[merged["src_path"].map(Path.exists)].copy()

    for col in ("age_approx", "sex", "anatom_site_general"):
        if col in merged.columns:
            merged[col] = merged[col].fillna("unknown")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for row in merged.itertuples(index=False):
        class_dir = args.out_dir / str(row.label)
        class_dir.mkdir(parents=True, exist_ok=True)
        dst_path = class_dir / f"{row.image_id}.jpg"
        try:
            with Image.open(row.src_path) as image:
                image = image.convert("RGB")
                image = image.resize((args.img_size, args.img_size), Image.BILINEAR)
                image.save(dst_path, quality=args.jpeg_quality)
        except Exception:
            continue

        record = {
            "image_id": row.image_id,
            "label": row.label,
            "image_path": dst_path.as_posix(),
        }
        for col in ("age_approx", "sex", "anatom_site_general"):
            if hasattr(row, col):
                record[col] = getattr(row, col)
        records.append(record)

    cleaned_df = pd.DataFrame(records)
    cleaned_path = args.out_dir / "labels_clean.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    print("ISIC2019 cleaning complete")
    print(f"- raw_dir={args.raw_dir.as_posix()}")
    print(f"- out_dir={args.out_dir.as_posix()}")
    print(f"- rows_exported={len(cleaned_df)}")
    print(f"- labels_csv={cleaned_path.as_posix()}")


if __name__ == "__main__":
    main()
