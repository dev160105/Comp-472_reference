from __future__ import annotations

import argparse
import importlib
import inspect
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from train import (
    CSVDataset,
    build_class_mapping,
    build_transforms,
    resolve_device,
    run_eval_epoch,
    run_train_epoch,
    save_json,
    save_training_curves,
    set_seed,
)


DATASET_ALIASES = {
    "ham1000": "HAM10000",
    "ham10000": "HAM10000",
    "skinds": "SkinDS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transfer learning training entry point with frozen or gradual unfreezing."
    )
    parser.add_argument("--dataset-name", required=True, help="Dataset folder under datasets/.")
    parser.add_argument("--model-name", required=True, help="Model module under models/.")
    parser.add_argument("--run-name", default=None, help="Optional run identifier.")
    parser.add_argument("--train-csv", type=Path, default=None, help="Optional train split CSV.")
    parser.add_argument("--val-csv", type=Path, default=None, help="Optional validation split CSV.")
    parser.add_argument("--backbone-mode", choices=["frozen", "gradual"], default="frozen")
    parser.add_argument(
        "--gradual-milestones",
        default="5,10",
        help="Comma-separated epoch milestones for gradual unfreezing (e.g., 5,10).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Number of epochs to wait for improvement before early stopping.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (.pt).")
    return parser.parse_args()


def normalize_dataset_name(raw_name: str, project_root: Path) -> str:
    key = raw_name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in DATASET_ALIASES:
        return DATASET_ALIASES[key]

    datasets_root = project_root / "datasets"
    for candidate in datasets_root.iterdir():
        if candidate.is_dir() and candidate.name.lower() == raw_name.strip().lower():
            return candidate.name

    return raw_name


def resolve_split_paths(args: argparse.Namespace, project_root: Path) -> tuple[Path, Path]:
    dataset_root = project_root / "datasets" / args.dataset_name
    default_splits = dataset_root / "splits"
    train_csv = args.train_csv or (default_splits / "train.csv")
    val_csv = args.val_csv or (default_splits / "val.csv")
    if not train_csv.exists():
        raise FileNotFoundError(f"Train split not found: {train_csv.as_posix()}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Validation split not found: {val_csv.as_posix()}")
    return train_csv, val_csv


def parse_milestones(raw: str) -> list[int]:
    if raw.strip() == "":
        return []

    milestones: list[int] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        value = int(cleaned)
        if value <= 0:
            raise ValueError("Gradual unfreezing milestones must be positive integers.")
        milestones.append(value)
    return sorted(set(milestones))


def load_pretrained_model(model_name: str, num_classes: int) -> nn.Module:
    module = importlib.import_module(f"models.{model_name}")
    builder_candidates = ["build_model", "create_model", "get_model"]

    for builder_name in builder_candidates:
        builder = getattr(module, builder_name, None)
        if callable(builder):
            signature = inspect.signature(builder)
            kwargs: dict[str, object] = {}
            if "num_classes" in signature.parameters:
                kwargs["num_classes"] = num_classes
            if "pretrained" in signature.parameters:
                kwargs["pretrained"] = True
            model = builder(**kwargs)
            if not isinstance(model, nn.Module):
                raise TypeError(
                    f"{module.__name__}.{builder_name} must return torch.nn.Module."
                )
            return model

    raise RuntimeError(
        f"Model module models/{model_name}.py must define one callable: "
        f"{', '.join(builder_candidates)}."
    )


def _set_module_trainable(module: nn.Module) -> bool:
    changed = False
    for param in module.parameters():
        if not param.requires_grad:
            param.requires_grad = True
            changed = True
    return changed


def freeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, "fc") and isinstance(model.fc, nn.Module):
        _set_module_trainable(model.fc)
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        _set_module_trainable(model.classifier)


def apply_unfreeze_stage(model: nn.Module, model_name: str, stage: int) -> tuple[bool, str]:
    name = model_name.lower()
    changed = False
    desc = "no-op"

    if name == "resnet50":
        if stage == 1 and hasattr(model, "layer4"):
            changed = _set_module_trainable(model.layer4)
            desc = "layer4"
        elif stage == 2 and hasattr(model, "layer3"):
            changed = _set_module_trainable(model.layer3)
            desc = "layer3"
        elif stage >= 3 and hasattr(model, "layer2"):
            changed = _set_module_trainable(model.layer2)
            if hasattr(model, "layer1"):
                changed = _set_module_trainable(model.layer1) or changed
            desc = "layer2+layer1"
    elif name == "mobilenetv2":
        if not hasattr(model, "features"):
            return False, "features-unavailable"
        if stage == 1:
            changed = _set_module_trainable(model.features[14:])
            desc = "features[14:]"
        elif stage == 2:
            changed = _set_module_trainable(model.features[7:])
            desc = "features[7:]"
        elif stage >= 3:
            changed = _set_module_trainable(model.features)
            desc = "all features"
    elif name == "vgg16":
        if not hasattr(model, "features"):
            return False, "features-unavailable"
        if stage == 1:
            changed = _set_module_trainable(model.features[24:])
            desc = "features[24:]"
        elif stage == 2:
            changed = _set_module_trainable(model.features[17:])
            desc = "features[17:]"
        elif stage >= 3:
            changed = _set_module_trainable(model.features)
            desc = "all features"
    else:
        if stage >= 1:
            changed = _set_module_trainable(model)
            desc = "full-model fallback"

    return changed, desc


def maybe_unfreeze_for_epoch(
    model: nn.Module,
    model_name: str,
    epoch: int,
    milestones: list[int],
    applied_stages: set[int],
) -> bool:
    target_stage = sum(epoch >= m for m in milestones)
    changed_any = False

    for stage in range(1, target_stage + 1):
        if stage in applied_stages:
            continue
        changed, desc = apply_unfreeze_stage(model, model_name, stage)
        applied_stages.add(stage)
        print(f"[Gradual] Stage {stage} applied at epoch {epoch}: {desc}")
        changed_any = changed_any or changed

    return changed_any


def build_optimizer(
    model: nn.Module, learning_rate: float, weight_decay: float
) -> torch.optim.Optimizer:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found for optimizer.")
    return torch.optim.Adam(trainable_params, lr=learning_rate, weight_decay=weight_decay)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent
    args.dataset_name = normalize_dataset_name(args.dataset_name, project_root)
    train_csv, val_csv = resolve_split_paths(args, project_root)
    class_names, class_to_index = build_class_mapping(train_csv, val_csv)

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    base_dir = project_root / "results" / args.dataset_name / args.model_name / "pretrained"
    run_dir = base_dir / run_name
    checkpoints_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    history_csv = metrics_dir / "training_history.csv"
    curves_path = metrics_dir / "training_curves.png"
    class_map_path = metrics_dir / "class_to_index.json"
    config_path = metrics_dir / "transfer_config.json"
    best_ckpt_path = checkpoints_dir / "best.pt"
    last_ckpt_path = checkpoints_dir / "last.pt"
    interrupted_ckpt_path = checkpoints_dir / "interrupted.pt"

    train_transform, val_transform = build_transforms(args.input_size)
    train_dataset = CSVDataset(train_csv, class_to_index, train_transform, project_root)
    val_dataset = CSVDataset(val_csv, class_to_index, val_transform, project_root)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = resolve_device(args.device)
    # Ensure project root is on sys.path so `importlib` can find top-level `models` package.
    sys.path.insert(0, str(project_root))
    model = load_pretrained_model(args.model_name, num_classes=len(class_names))
    model.to(device)
    freeze_backbone(model)

    milestones = parse_milestones(args.gradual_milestones) if args.backbone_mode == "gradual" else []
    applied_stages: set[int] = set()
    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    save_json(
        class_map_path,
        {"dataset": args.dataset_name, "class_to_index": class_to_index},
    )
    args_serializable = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    save_json(
        config_path,
        {
            **args_serializable,
            "dataset_name": args.dataset_name,
            "output_dir": run_dir.as_posix(),
            "run_name": run_name,
            "use_pretrained": True,
            "gradual_milestones": milestones,
        },
    )

    history: list[dict[str, float]] = []
    best_val_acc = -1.0
    epochs_without_improvement = 0
    start_epoch = 1

    if args.resume and args.resume.exists():
        print(f"--> Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if history_csv.exists():
            history = pd.read_csv(history_csv).to_dict("records")
            if history:
                best_val_acc = max(row["val_acc"] for row in history)
                print(f"--> Restored history. Previous best validation accuracy: {best_val_acc:.4f}")

    print("Starting transfer learning training")
    print(f"- dataset={args.dataset_name}")
    print(f"- model={args.model_name}")
    print(f"- mode={args.backbone_mode}")
    if milestones:
        print(f"- gradual_milestones={milestones}")
    print(f"- run={run_name}")
    print(f"- output_dir={run_dir.as_posix()}")
    print(f"- device={device}")
    print(f"- num_classes={len(class_names)}")
    print(f"- train_samples={len(train_dataset)}")
    print(f"- val_samples={len(val_dataset)}")
    print("Press Ctrl+C at any time to save progress and exit gracefully.")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if args.backbone_mode == "gradual":
                if maybe_unfreeze_for_epoch(model, args.model_name, epoch, milestones, applied_stages):
                    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)
                    print(f"[Gradual] Optimizer rebuilt at epoch {epoch} after unfreezing.")

            epoch_start = time.time()
            train_loss, train_acc = run_train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc = run_eval_epoch(model, val_loader, criterion, device)
            epoch_sec = time.time() - epoch_start

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time_sec": round(epoch_sec, 2),
            }
            history.append(row)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_to_index": class_to_index,
                "args": vars(args),
                "run_name": run_name,
                "mode": args.backbone_mode,
                "gradual_milestones": milestones,
                "metrics": row,
            }
            torch.save(checkpoint, last_ckpt_path)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_without_improvement = 0
                torch.save(checkpoint, best_ckpt_path)
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    except KeyboardInterrupt:
        print("\n[MANUAL STOP] Training interrupted. Saving exact state...")
        interrupted_ckpt = {
            "epoch": epoch if "epoch" in locals() else start_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_to_index": class_to_index,
            "args": vars(args),
            "run_name": run_name,
            "mode": args.backbone_mode,
            "gradual_milestones": milestones,
        }
        torch.save(interrupted_ckpt, interrupted_ckpt_path)
        print(f"State saved to {interrupted_ckpt_path.as_posix()}.")

    finally:
        if history:
            pd.DataFrame(history).to_csv(history_csv, index=False)
            saved_curves = save_training_curves(history, curves_path)
            if saved_curves:
                print(f"- training_curves={curves_path.as_posix()}")
        print("Transfer learning training finished")
        print(f"- best_val_acc={best_val_acc:.4f}")
        print(f"- checkpoint_best={best_ckpt_path.as_posix()}")
        print(f"- history_csv={history_csv.as_posix()}")


if __name__ == "__main__":
    main()
