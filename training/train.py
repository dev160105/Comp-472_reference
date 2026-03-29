from __future__ import annotations

import argparse
import importlib
import inspect
import json
import random
import time
from collections import Counter  # used to count per-class sample frequencies
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REQUIRED_COLUMNS = {"image_path", "label"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reusable CSV-based model training template.")
    parser.add_argument("--dataset-name", required=True, help="Dataset folder name under datasets/.")
    parser.add_argument("--model-name", required=True, help="Model module name under models/ (e.g., resnet50).")
    parser.add_argument("--run-name", default=None, help="Optional run identifier. Defaults to timestamp.")
    parser.add_argument("--train-csv", type=Path, default=None, help="Optional explicit train split CSV path.")
    parser.add_argument("--val-csv", type=Path, default=None, help="Optional explicit validation split CSV path.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=224, help="Image size after resize.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--use-pretrained", action="store_true", help="Pass pretrained=True to model builder if supported.")
    parser.add_argument(
        "--balance",
        action="store_true",
        # When set, activates two complementary imbalance-handling strategies:
        #   1. Weighted CrossEntropyLoss  — rare classes contribute more to the loss.
        #   2. WeightedRandomSampler      — each training batch is drawn with balanced
        #                                   class representation (no data is discarded).
        # This flag is purely opt-in: omitting it keeps the original behaviour unchanged,
        # so other datasets that are already balanced are not affected.
        help="Counter class imbalance with weighted loss + weighted random sampler.",
    )
    #added to stop after a certain of epochs not improved
    parser.add_argument("--patience", type=int, default=5,help="Number of epochs to wait for improvement before stopping.")
    #added to resume training from a checkpoint
    parser.add_argument("--resume", type=Path, default=None, help="Path to a checkpoint (.pt) to resume training.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.") #checks if uses NVIDIA GPU to run the training
        return torch.device("cuda")
    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.") # check if uses Apple device to run the training
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# Resize the input image to a fixed size, apply data augmentation during training, and normalize using ImageNet statistics.
# Even if the dataset has already been resized in preprocessing part, we still apply this resizing to  make sure all images are the same size 
# and to be compatible with pretrained models that expect a certain input size.
def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


class CSVDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        class_to_index: dict[str, int],
        transform: transforms.Compose,
        project_root: Path,
    ) -> None:
        self.csv_path = csv_path
        self.class_to_index = class_to_index
        self.transform = transform
        self.project_root = project_root

        dataframe = pd.read_csv(csv_path)
        missing_cols = REQUIRED_COLUMNS.difference(dataframe.columns)
        if missing_cols:
            cols = ", ".join(sorted(missing_cols))
            raise ValueError(f"{csv_path.as_posix()} missing required columns: {cols}")

        self.records = dataframe[["image_path", "label"]].copy()
        self.records["label"] = self.records["label"].astype(str)
        self.records["image_path"] = self.records["image_path"].astype(str)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.records.iloc[idx]
        image_path = self._resolve_image_path(row["image_path"])
        label_name = row["label"]

        if label_name not in self.class_to_index:
            raise KeyError(f"Label '{label_name}' not found in class mapping.")

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image)

        label_index = self.class_to_index[label_name]
        return image_tensor, label_index

    def _resolve_image_path(self, raw_path: str) -> Path:
        path_obj = Path(raw_path)
        candidates = [path_obj, self.project_root / path_obj]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"Image not found for path '{raw_path}' from split file {self.csv_path.as_posix()}"
        )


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


def build_class_mapping(train_csv: Path, val_csv: Path) -> tuple[list[str], dict[str, int]]:
    train_labels = pd.read_csv(train_csv)["label"].astype(str)
    val_labels = pd.read_csv(val_csv)["label"].astype(str)
    class_names = sorted(set(train_labels).union(set(val_labels)))
    class_to_index = {label: idx for idx, label in enumerate(class_names)}
    return class_names, class_to_index


def load_model(model_name: str, num_classes: int) -> nn.Module:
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
                kwargs["pretrained"] = False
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


def run_train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


def build_class_weights(
    train_csv: Path,
    class_to_index: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[float]]:
    """Compute inverse-frequency class weights from the training CSV.

    Returns:
        class_weights  – 1-D tensor of shape (num_classes,) for CrossEntropyLoss.
        sample_weights – per-sample float list for WeightedRandomSampler.

    Formula: weight[c] = total_samples / (num_classes * count[c])
    This is the standard sklearn 'balanced' strategy — rare classes get higher
    weight so the loss treats every class equally regardless of sample count.
    """
    labels = pd.read_csv(train_csv)["label"].astype(str).tolist()
    counts = Counter(labels)
    n_total = len(labels)
    n_classes = len(class_to_index)

    class_weights = torch.zeros(n_classes, dtype=torch.float32)
    for label, idx in class_to_index.items():
        # Avoid division by zero for any class absent from training split.
        class_weights[idx] = n_total / (n_classes * max(counts.get(label, 1), 1))

    # Each sample gets the weight of its class — used by WeightedRandomSampler
    # to make every batch contain roughly equal examples from every class.
    sample_weights = [class_weights[class_to_index[lbl]].item() for lbl in labels]

    print("Class weights (imbalance correction):")
    for label, idx in sorted(class_to_index.items(), key=lambda kv: kv[1]):
        print(f"  {label}: count={counts.get(label, 0)}, weight={class_weights[idx]:.4f}")

    return class_weights.to(device), sample_weights


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_training_curves(history: list[dict[str, float]], output_path: Path) -> bool:
    if not history:
        return False

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARNING] Could not save training curves: {exc}")
        return False

    history_df = pd.DataFrame(history)
    if history_df.empty:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train_loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="train_acc")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent
    train_csv, val_csv = resolve_split_paths(args, project_root)
    class_names, class_to_index = build_class_mapping(train_csv, val_csv)

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = project_root / "results" / args.dataset_name / args.model_name / run_name
    checkpoints_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_transform, val_transform = build_transforms(args.input_size)
    train_dataset = CSVDataset(train_csv, class_to_index, train_transform, project_root)
    val_dataset = CSVDataset(val_csv, class_to_index, val_transform, project_root)

    # val_loader is always unshuffled — we evaluate on the true distribution.
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = resolve_device(args.device)
    # Ensure project root is on sys.path so `importlib` can find top-level `models` package
    sys.path.insert(0, str(project_root))
    model = load_model(args.model_name, num_classes=len(class_names))
    model.to(device)

    if args.balance:
        # --balance was requested: build inverse-frequency weights from the training labels.
        class_weights, sample_weights = build_class_weights(train_csv, class_to_index, device)

        # 1. Weighted loss: rare-class errors contribute proportionally more to the gradient.
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # 2. Weighted sampler: each batch is drawn so every class appears roughly equally.
        #    replacement=True is required because minority classes have fewer samples than
        #    the number of draws needed to fill a balanced epoch.
        #    Note: sampler and shuffle are mutually exclusive — we use sampler here.
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,          # replaces shuffle=True
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        # Default behaviour: plain loss, random shuffle — unchanged from original.
        criterion = nn.CrossEntropyLoss()
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    save_json(
        metrics_dir / "class_to_index.json",
        {"dataset": args.dataset_name, "class_to_index": class_to_index},
    )

    total_params, trainable_params = count_parameters(model)
    config_payload = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_payload["total_params"] = total_params
    config_payload["trainable_params"] = trainable_params
    save_json(metrics_dir / "train_config.json", config_payload)

    print("Starting training")
    print(f"- dataset={args.dataset_name}")
    print(f"- model={args.model_name}")
    print(f"- run={run_name}")
    print(f"- device={device}")
    print(f"- num_classes={len(class_names)}")
    print(f"- total_params={total_params:,}")
    print(f"- trainable_params={trainable_params:,}")
    print(f"- train_samples={len(train_dataset)}")
    print(f"- val_samples={len(val_dataset)}")

    history: list[dict[str, float]] = []
    best_val_acc = -1.0
    #To stop when gets to a certain amount of epochs not being improved
    epochs_without_improvement = 0
    start_epoch = 1

    #checks if there is a saved point to resume from
    if args.resume and args.resume.exists():
        print(f"--> Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        
        history_csv = metrics_dir / "training_history.csv"
        #loads previous history so we dont lose the old graphs
        if history_csv.exists():
            history = pd.read_csv(history_csv).to_dict("records")
            if history:
                best_val_acc = max([row["val_acc"] for row in history])
                print(f"--> Restored history. Previous best validation accuracy: {best_val_acc:.4f}")

    print("Press Ctrl+C at any time to save progress and exit gracefully.")

    #to stop the code manually without losing progress
    try:
        for epoch in range(start_epoch, args.epochs + 1):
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
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"time={epoch_sec:.1f}s"
            )

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_to_index": class_to_index,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "metrics": row,
            }
            torch.save(checkpoint, checkpoints_dir / "last.pt")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_without_improvement = 0
                torch.save(checkpoint, checkpoints_dir / "best.pt")
            else:
                #adds 1 to the variable if no improvement of epoch
                epochs_without_improvement +=1

            #stopping statement
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    #what happens when we press ctrl+c to stop
    except KeyboardInterrupt:
        print("\n[MANUAL STOP] Training interrupted. Saving exact state...")
        interrupted_ckpt = {
            "epoch": epoch if 'epoch' in locals() else start_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_to_index": class_to_index,
            "args": vars(args),
        }
        torch.save(interrupted_ckpt, checkpoints_dir / "interrupted.pt")
        print("State saved to interrupted.pt.")

    finally:
        curves_path = metrics_dir / "training_curves.png"
        if history:
            pd.DataFrame(history).to_csv(metrics_dir / "training_history.csv", index=False)
            saved_curves = save_training_curves(history, curves_path)
            if saved_curves:
                print(f"- training_curves={curves_path.as_posix()}")
        print("Training finished")
        print(f"- best_val_acc={best_val_acc:.4f}")
        print(f"- checkpoint_best={ (checkpoints_dir / 'best.pt').as_posix() }")
        print(f"- history_csv={ (metrics_dir / 'training_history.csv').as_posix() }")

if __name__ == "__main__":
    main()
