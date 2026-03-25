from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from train import (
    CSVDataset,
    build_class_mapping,
    build_class_weights,
    build_transforms,
    resolve_device,
    run_eval_epoch,
    run_train_epoch,
    save_json,
    set_seed,
    load_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid search over hyperparameters.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--learning-rates",
        default="1e-2,1e-3,1e-4",
        help="Comma-separated learning rates to try.",
    )
    parser.add_argument(
        "--batch-sizes",
        default="16,32,64",
        help="Comma-separated batch sizes to try.",
    )
    parser.add_argument(
        "--weight-decays",
        default="1e-4,1e-3",
        help="Comma-separated weight decay values to try.",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Use class-weighted loss + WeightedRandomSampler for imbalanced datasets.",
    )
    return parser.parse_args()


def resolve_split_paths(args: argparse.Namespace, project_root: Path) -> tuple[Path, Path]:
    dataset_root = project_root / "datasets" / args.dataset_name
    default_splits = dataset_root / "splits"
    train_csv = args.train_csv or (default_splits / "train.csv")
    val_csv = args.val_csv or (default_splits / "val.csv")
    if not train_csv.exists():
        raise FileNotFoundError(f"Train split not found: {train_csv}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Val split not found: {val_csv}")
    return train_csv, val_csv


def parse_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def run_trial(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    lr: float,
    weight_decay: float,
    epochs: int,
    device: torch.device,
) -> tuple[float, list[dict]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_eval_epoch(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        if val_acc > best_val_acc:
            best_val_acc = val_acc

    return best_val_acc, history


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    train_csv, val_csv = resolve_split_paths(args, project_root)
    class_names, class_to_index = build_class_mapping(train_csv, val_csv)
    num_classes = len(class_names)

    train_transform, val_transform = build_transforms(args.input_size)

    device = resolve_device(args.device)

    learning_rates = parse_floats(args.learning_rates)
    batch_sizes = parse_ints(args.batch_sizes)
    weight_decays = parse_floats(args.weight_decays)

    combinations = list(itertools.product(learning_rates, batch_sizes, weight_decays))
    print(f"Running {len(combinations)} trials on {args.dataset_name} / {args.model_name}")

    run_name = datetime.now().strftime("tune_%Y%m%d_%H%M%S")
    out_dir = project_root / "results" / args.dataset_name / args.model_name / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(out_dir / "tune_config.json", {
        "dataset_name": args.dataset_name,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "learning_rates": learning_rates,
        "batch_sizes": batch_sizes,
        "weight_decays": weight_decays,
        "balance": args.balance,
        "seed": args.seed,
    })

    # Pre-compute class weights once if --balance is set.
    if args.balance:
        class_weights, sample_weights = build_class_weights(train_csv, class_to_index, device)
    else:
        class_weights, sample_weights = None, None

    results = []

    for i, (lr, batch_size, wd) in enumerate(combinations, 1):
        print(f"\nTrial {i}/{len(combinations)} | lr={lr} bs={batch_size} wd={wd}")

        train_dataset = CSVDataset(train_csv, class_to_index, train_transform, project_root)
        val_dataset = CSVDataset(val_csv, class_to_index, val_transform, project_root)

        if args.balance:
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            criterion = nn.CrossEntropyLoss()

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        model = load_model(args.model_name, num_classes)
        model.to(device)

        best_val_acc, history = run_trial(model, train_loader, val_loader, criterion, lr, wd, args.epochs, device)

        trial_result = {
            "trial": i,
            "lr": lr,
            "batch_size": batch_size,
            "weight_decay": wd,
            "best_val_acc": best_val_acc,
        }
        results.append(trial_result)
        print(f"  best_val_acc={best_val_acc:.4f}")

        trial_dir = out_dir / f"trial_{i:03d}_lr{lr}_bs{batch_size}_wd{wd}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(trial_dir / "history.csv", index=False)
        save_json(trial_dir / "result.json", trial_result)

    results_df = pd.DataFrame(results).sort_values("best_val_acc", ascending=False)
    results_df.to_csv(out_dir / "all_results.csv", index=False)

    best = results_df.iloc[0]
    print("\nBest configuration:")
    print(f"  lr={best['lr']}  batch_size={best['batch_size']}  weight_decay={best['weight_decay']}")
    print(f"  best_val_acc={best['best_val_acc']:.4f}")
    print(f"\nAll results saved to: {out_dir}")


if __name__ == "__main__":
    main()
