"""
Compute and report parameter count + estimated FLOPS for each CNN model.

Required by guideline Section 3b:
  "Describe the computational complexities of the selected CNN models for
   training and validation phases in terms of wall clock time for one-epoch
   training as well as number of FLOPS calculation."

Usage:
    cd training/
    python compute_complexity.py --num-classes 4 --input-size 224
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path

import torch
from torch import nn


MODEL_NAMES = ["resnet50", "mobilenetv2", "vgg16"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report param count + FLOPS per model.")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--output-json", type=Path, default=None,
                        help="Optional path to save results as JSON.")
    return parser.parse_args()


def load_model(model_name: str, num_classes: int) -> nn.Module:
    module = importlib.import_module(f"models.{model_name}")
    for name in ["build_model", "create_model", "get_model"]:
        builder = getattr(module, name, None)
        if callable(builder):
            sig = inspect.signature(builder)
            kwargs: dict = {}
            if "num_classes" in sig.parameters:
                kwargs["num_classes"] = num_classes
            if "pretrained" in sig.parameters:
                kwargs["pretrained"] = False
            return builder(**kwargs)
    raise RuntimeError(f"No builder in models/{model_name}.py")


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_flops(model: nn.Module, input_size: int) -> int | None:
    """Estimate forward-pass FLOPS using torch.utils.flop_counter if available."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    dummy = torch.randn(1, 3, input_size, input_size)
    model.eval()
    with FlopCounterMode(model, display=False) as counter:
        model(dummy)
    return counter.get_total_flops()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    results = []
    header = f"{'Model':<15} {'Total Params':>14} {'Trainable':>14} {'FLOPS':>18}"
    print(header)
    print("-" * len(header))

    for name in MODEL_NAMES:
        model = load_model(name, args.num_classes)
        total, trainable = count_params(model)
        flops = estimate_flops(model, args.input_size)

        flops_str = f"{flops:,}" if flops is not None else "N/A (torch<2.1)"
        print(f"{name:<15} {total:>14,} {trainable:>14,} {flops_str:>18}")

        results.append({
            "model": name,
            "total_params": total,
            "trainable_params": trainable,
            "flops": flops,
            "input_size": args.input_size,
            "num_classes": args.num_classes,
        })

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved -> {args.output_json}")


if __name__ == "__main__":
    main()
