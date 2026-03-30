from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

# ──────────────────────────────────────────────────────────────
# Constants (same as train.py)
# ──────────────────────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
REQUIRED_COLUMNS = {"image_path", "label"}


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained skin-lesion classifier.")
    parser.add_argument("--checkpoint",    type=Path, required=True,
                        help="Path to best.pt checkpoint saved by train.py.")
    parser.add_argument("--test-csv",      type=Path, required=True,
                        help="CSV with columns image_path, label for the test split.")
    parser.add_argument("--model-name",    required=True,
                        help="Model module name under models/ (e.g., resnet50).")
    parser.add_argument("--output-dir",    type=Path, default=None,
                        help="Where to save results. Defaults to <checkpoint_dir>/eval/.")
    parser.add_argument("--input-size",    type=int, default=224)
    parser.add_argument("--batch-size",    type=int, default=32)
    parser.add_argument("--num-workers",   type=int, default=4)
    parser.add_argument("--device",        default="auto",
                        choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--gradcam-samples", type=int, default=8,
                        help="Number of test images to visualise with Grad-CAM (0 to skip).")
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# Device helper  (identical logic to train.py)
# ──────────────────────────────────────────────────────────────
def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────
# Dataset  (mirrors CSVDataset in train.py)
# ──────────────────────────────────────────────────────────────
class CSVDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        class_to_index: dict[str, int],
        transform: transforms.Compose,
        project_root: Path,
    ) -> None:
        self.class_to_index = class_to_index
        self.transform = transform
        self.project_root = project_root

        df = pd.read_csv(csv_path)
        missing = REQUIRED_COLUMNS.difference(df.columns)
        if missing:
            raise ValueError(f"{csv_path} missing columns: {', '.join(sorted(missing))}")

        self.records = df[["image_path", "label"]].copy()
        self.records["label"]      = self.records["label"].astype(str)
        self.records["image_path"] = self.records["image_path"].astype(str)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.records.iloc[idx]
        path = self._resolve(row["image_path"])
        label_idx = self.class_to_index[row["label"]]
        with Image.open(path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, label_idx

    def _resolve(self, raw: str) -> Path:
        for candidate in [Path(raw), self.project_root / raw]:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Image not found: {raw!r}")


# ──────────────────────────────────────────────────────────────
# Model loader  (same pattern as train.py)
# ──────────────────────────────────────────────────────────────
def load_model_from_checkpoint(
    model_name: str,
    checkpoint: dict,
    device: torch.device,
) -> nn.Module:
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    module = importlib.import_module(f"models.{model_name}")

    num_classes = len(checkpoint["class_to_index"])
    for builder_name in ["build_model", "create_model", "get_model"]:
        builder = getattr(module, builder_name, None)
        if callable(builder):
            sig = inspect.signature(builder)
            kwargs: dict = {}
            if "num_classes" in sig.parameters:
                kwargs["num_classes"] = num_classes
            if "pretrained" in sig.parameters:
                kwargs["pretrained"] = False   # weights come from checkpoint
            model = builder(**kwargs)
            model.load_state_dict(checkpoint["model_state_dict"])
            return model.to(device)

    raise RuntimeError(f"No valid builder found in models/{model_name}.py")


# ──────────────────────────────────────────────────────────────
# Inference pass – returns predictions, true labels, probabilities
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()

        all_preds.append(preds)
        all_labels.append(labels.numpy())
        all_probs.append(probs)

    return (
        np.concatenate(all_preds),
        np.concatenate(all_labels),
        np.concatenate(all_probs),
    )


# ──────────────────────────────────────────────────────────────
# Metric helpers
# ──────────────────────────────────────────────────────────────
def compute_roc_auc(
    labels: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> float:
    """Macro-average One-vs-Rest ROC-AUC; gracefully handles missing classes."""
    try:
        if num_classes == 2:
            return float(roc_auc_score(labels, probs[:, 1]))
        return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError as exc:
        print(f"[WARNING] ROC-AUC could not be computed: {exc}")
        return float("nan")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────────────────────
def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) - 1)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix → {output_path}")


def plot_roc_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """One-vs-Rest ROC curve per class, plus macro average."""
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(9, 7))

    mean_tpr = np.zeros(100)
    mean_fpr = np.linspace(0, 1, 100)
    valid = 0

    for i, name in enumerate(class_names):
        binary = (labels == i).astype(int)
        if binary.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(binary, probs[:, i])
        auc_val = roc_auc_score(binary, probs[:, i])
        ax.plot(fpr, tpr, lw=1, alpha=0.5, label=f"{name} (AUC={auc_val:.2f})")
        mean_tpr += np.interp(mean_fpr, fpr, tpr)
        valid += 1

    if valid:
        mean_tpr /= valid
        macro_auc = np.trapezoid(mean_tpr, mean_fpr)
        ax.plot(mean_fpr, mean_tpr, "k--", lw=2,
                label=f"Macro avg (AUC={macro_auc:.2f})")

    ax.plot([0, 1], [0, 1], "gray", linestyle=":", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right", fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved ROC curves        → {output_path}")


# ──────────────────────────────────────────────────────────────
# Grad-CAM
# ──────────────────────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Automatically finds the last Conv2d layer in the model.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._features: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hook_handles: list = []
        self._target_layer = self._find_last_conv(model)
        self._register_hooks()

    # ----------------------------------------------------------
    @staticmethod
    def _find_last_conv(model: nn.Module) -> nn.Module:
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise RuntimeError("No Conv2d layer found in model.")
        return last_conv

    # ----------------------------------------------------------
    def _register_hooks(self) -> None:
        def forward_hook(_, __, output):
            self._features = output.detach()

        def backward_hook(_, __, grad_output):
            self._gradients = grad_output[0].detach()

        self._hook_handles.append(
            self._target_layer.register_forward_hook(forward_hook)
        )
        self._hook_handles.append(
            self._target_layer.register_full_backward_hook(backward_hook)
        )

    # ----------------------------------------------------------
    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()

    # ----------------------------------------------------------
    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """
        Returns a (H, W) heatmap in [0, 1] for the given class index
        (defaults to predicted class).
        """
        self.model.eval()
        input_tensor = input_tensor.unsqueeze(0)   # (1, C, H, W)
        input_tensor.requires_grad_(True)

        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Global-average-pool the gradients over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self._features).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam


def save_gradcam_grid(
    model: nn.Module,
    dataset: CSVDataset,
    class_names: list[str],
    device: torch.device,
    output_path: Path,
    n_samples: int = 8,
) -> None:
    """Pick n_samples images, overlay Grad-CAM heatmap, save grid."""

    gradcam = GradCAM(model)
    # Disable in-place ReLU to avoid conflict with Grad-CAM backward hooks
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    indices = np.random.choice(len(dataset), size=min(n_samples, len(dataset)), replace=False)
    cols = 4
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for plot_idx, data_idx in enumerate(indices):
        tensor, true_label = dataset[data_idx]
        tensor_dev = tensor.unsqueeze(0).to(device)

        # Forward to get prediction
        model.eval()
        with torch.no_grad():
            pred_idx = int(model(tensor_dev).argmax(dim=1).item())

        # Grad-CAM requires grad
        cam = gradcam.generate(tensor.to(device), class_idx=pred_idx)

        # Reconstruct original image for display
        mean = np.array(IMAGENET_MEAN)[:, None, None]
        std  = np.array(IMAGENET_STD)[:, None, None]
        img_np = (tensor.numpy() * std + mean).clip(0, 1).transpose(1, 2, 0)

        h, w = img_np.shape[:2]
        cam_resized = np.array(
            Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ) / 255.0

        ax = axes[plot_idx]
        ax.imshow(img_np)
        ax.imshow(cam_resized, cmap="jet", alpha=0.45)
        true_name = class_names[true_label]
        pred_name = class_names[pred_idx]
        color = "green" if true_label == pred_idx else "red"
        ax.set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=7, color=color)
        ax.axis("off")

    gradcam.remove_hooks()
    fig.suptitle("Grad-CAM Visualisations", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved Grad-CAM grid     → {output_path}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # ── resolve output directory ───────────────────────────────
    out_dir: Path = args.output_dir or args.checkpoint.parent.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load checkpoint ────────────────────────────────────────
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    class_to_index: dict[str, int] = ckpt["class_to_index"]
    class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda x: x[1])]
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    # ── load model ─────────────────────────────────────────────
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    model = load_model_from_checkpoint(args.model_name, ckpt, device)
    model.eval()

    # ── build test dataset / loader ────────────────────────────
    test_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_dataset = CSVDataset(args.test_csv, class_to_index, test_transform, project_root)
    test_loader  = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"Test samples: {len(test_dataset)}")

    # ── run inference ──────────────────────────────────────────
    print("\nRunning inference …")
    preds, labels, probs = run_inference(model, test_loader, device)

    # ── core metrics ───────────────────────────────────────────
    acc     = accuracy_score(labels, preds)
    roc_auc = compute_roc_auc(labels, probs, num_classes)
    report  = classification_report(
        labels, preds, target_names=class_names, output_dict=True, zero_division=0
    )
    cm      = confusion_matrix(labels, preds)

    # ── print summary ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy : {acc:.4f}  ({acc * 100:.2f} %)")
    print(f"  ROC-AUC  : {roc_auc:.4f}  (macro OvR)")
    print(f"  Macro F1 : {report['macro avg']['f1-score']:.4f}")
    print(f"  Macro P  : {report['macro avg']['precision']:.4f}")
    print(f"  Macro R  : {report['macro avg']['recall']:.4f}")
    print("=" * 60)
    print("\nPer-class report:")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))

    # ── save metrics as JSON ───────────────────────────────────
    metrics_payload = {
        "accuracy":   acc,
        "roc_auc":    roc_auc,
        "macro_f1":   report["macro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall":    report["macro avg"]["recall"],
        "per_class":  {
            name: {
                "precision": report[name]["precision"],
                "recall":    report[name]["recall"],
                "f1-score":  report[name]["f1-score"],
                "support":   report[name]["support"],
            }
            for name in class_names if name in report
        },
    }
    save_json(out_dir / "metrics.json", metrics_payload)
    print(f"\n  Saved metrics JSON      → {out_dir / 'metrics.json'}")

    # ── confusion matrix plot ──────────────────────────────────
    plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png")

    # ── ROC curves plot ────────────────────────────────────────
    plot_roc_curves(labels, probs, class_names, out_dir / "roc_curves.png")

    # ── Grad-CAM visualisations ────────────────────────────────
    if args.gradcam_samples > 0:
        print("\nGenerating Grad-CAM visualisations …")
        save_gradcam_grid(
            model, test_dataset, class_names, device,
            out_dir / "gradcam_grid.png",
            n_samples=args.gradcam_samples,
        )

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
