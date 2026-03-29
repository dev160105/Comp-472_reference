from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Grad-CAM on a set of images.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to best.pt saved by train.py.")
    parser.add_argument("--model-name", required=True,
                        help="Model module name under models/.")
    parser.add_argument("--image-dir", type=Path, default=None,
                        help="Directory of images to visualize. Uses test split if not set.")
    parser.add_argument("--test-csv", type=Path, default=None,
                        help="CSV with image_path and label columns.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where to save the output grid. Defaults to checkpoint dir.")
    parser.add_argument("--n-samples", type=int, default=16,
                        help="Number of images to include in the grid.")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser.parse_args()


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
                kwargs["pretrained"] = False
            model = builder(**kwargs)
            model.load_state_dict(checkpoint["model_state_dict"])
            return model.to(device)

    raise RuntimeError(f"No valid builder found in models/{model_name}.py")


class GradCAM:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._features: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list = []
        self._target = self._find_last_conv(model)
        self._register_hooks()

    @staticmethod
    def _find_last_conv(model: nn.Module) -> nn.Module:
        last_conv = None
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise RuntimeError("No Conv2d layer found in model.")
        return last_conv

    def _register_hooks(self) -> None:
        def fwd(_, __, out):
            self._features = out.detach()

        def bwd(_, __, grad_out):
            self._gradients = grad_out[0].detach()

        self._handles.append(self._target.register_forward_hook(fwd))
        self._handles.append(self._target.register_full_backward_hook(bwd))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()

    def generate(self, tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        inp = tensor.unsqueeze(0)
        inp.requires_grad_(True)

        logits = self.model(inp)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._features).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()

        lo, hi = cam.min(), cam.max()
        if hi - lo > 1e-8:
            cam = (cam - lo) / (hi - lo)
        return cam


def collect_image_paths(args: argparse.Namespace) -> list[tuple[Path, str | None]]:
    entries: list[tuple[Path, str | None]] = []

    if args.test_csv is not None and args.test_csv.exists():
        import pandas as pd
        df = pd.read_csv(args.test_csv)
        for _, row in df.iterrows():
            p = Path(str(row["image_path"]))
            label = str(row["label"]) if "label" in df.columns else None
            if p.exists():
                entries.append((p, label))

    elif args.image_dir is not None and args.image_dir.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in sorted(args.image_dir.glob(ext)):
                entries.append((p, None))

    return entries


def overlay_cam(img_np: np.ndarray, cam: np.ndarray) -> np.ndarray:
    h, w = img_np.shape[:2]
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0
    heatmap = plt.cm.jet(cam_resized)[..., :3]
    return np.clip(img_np * 0.55 + heatmap * 0.45, 0, 1)


def save_grid(
    entries: list[tuple[Path, str | None]],
    model: nn.Module,
    class_names: list[str],
    device: torch.device,
    input_size: int,
    output_path: Path,
    n_samples: int,
) -> None:
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    entries = entries[:n_samples]
    cols = 4
    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    gradcam = GradCAM(model)

    for i, (img_path, true_label) in enumerate(entries):
        with Image.open(img_path) as raw:
            tensor = transform(raw.convert("RGB"))

        with torch.no_grad():
            pred_idx = int(model(tensor.unsqueeze(0).to(device)).argmax(dim=1).item())

        cam = gradcam.generate(tensor.to(device), class_idx=pred_idx)

        mean = np.array(IMAGENET_MEAN)[:, None, None]
        std = np.array(IMAGENET_STD)[:, None, None]
        img_np = (tensor.numpy() * std + mean).clip(0, 1).transpose(1, 2, 0)
        blended = overlay_cam(img_np, cam)

        pred_name = class_names[pred_idx]
        title = f"Pred: {pred_name}"
        color = "black"
        if true_label is not None:
            true_idx = next((j for j, n in enumerate(class_names) if n == true_label), None)
            color = "green" if true_idx == pred_idx else "red"
            title = f"True: {true_label}\nPred: {pred_name}"

        axes[i].imshow(blended)
        axes[i].set_title(title, fontsize=7, color=color)
        axes[i].axis("off")

    gradcam.remove_hooks()
    fig.suptitle("Grad-CAM Visualizations", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved Grad-CAM grid -> {output_path}")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_to_index: dict[str, int] = ckpt["class_to_index"]
    class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda x: x[1])]

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    model = load_model_from_checkpoint(args.model_name, ckpt, device)
    model.eval()

    entries = collect_image_paths(args)
    if not entries:
        print("No images found. Provide --test-csv or --image-dir.")
        return

    out_dir = args.output_dir or args.checkpoint.parent.parent / "gradcam"
    output_path = out_dir / "gradcam_grid.png"

    save_grid(entries, model, class_names, device, args.input_size, output_path, args.n_samples)
    print(f"Done. Output: {output_path}")


if __name__ == "__main__":
    main()
