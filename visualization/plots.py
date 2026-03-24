from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate summary plots and result tables from training runs.")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Root results directory. Defaults to <project_root>/results.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where to save generated plots. Defaults to <results-dir>/summary.")
    return parser.parse_args()


def find_runs(results_dir: Path) -> list[Path]:
    runs = []
    for metrics_path in results_dir.rglob("metrics.json"):
        runs.append(metrics_path.parent)
    return sorted(runs)


def load_metrics(metrics_dir: Path) -> dict | None:
    path = metrics_dir / "metrics.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_history(metrics_dir: Path) -> pd.DataFrame | None:
    path = metrics_dir / "training_history.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def infer_label(metrics_dir: Path) -> str:
    parts = metrics_dir.parts
    try:
        results_idx = next(i for i, p in enumerate(parts) if p == "results")
        dataset = parts[results_idx + 1]
        model = parts[results_idx + 2]
        run = parts[results_idx + 3]
        return f"{dataset}/{model}/{run}"
    except (StopIteration, IndexError):
        return metrics_dir.as_posix()


def build_summary_table(runs: list[Path]) -> pd.DataFrame:
    rows = []
    for metrics_dir in runs:
        m = load_metrics(metrics_dir)
        if m is None:
            continue
        label = infer_label(metrics_dir)
        parts = label.split("/")
        rows.append({
            "dataset": parts[0] if len(parts) > 0 else "",
            "model": parts[1] if len(parts) > 1 else "",
            "run": parts[2] if len(parts) > 2 else "",
            "accuracy": round(m.get("accuracy", float("nan")), 4),
            "macro_f1": round(m.get("macro_f1", float("nan")), 4),
            "macro_precision": round(m.get("macro_precision", float("nan")), 4),
            "macro_recall": round(m.get("macro_recall", float("nan")), 4),
            "roc_auc": round(m.get("roc_auc", float("nan")), 4),
        })
    return pd.DataFrame(rows)


def plot_training_curves(history: pd.DataFrame, label: str, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title(f"Loss — {label}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["epoch"], history["train_acc"], label="train")
    axes[1].plot(history["epoch"], history["val_acc"], label="val")
    axes[1].set_title(f"Accuracy — {label}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved training curves -> {output_path}")


def plot_accuracy_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    if summary.empty:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(summary) * 0.8), 5))
    labels = summary["dataset"] + "\n" + summary["model"]
    x = range(len(labels))

    ax.bar(x, summary["accuracy"], label="Accuracy", alpha=0.8)
    ax.bar(x, summary["macro_f1"], label="Macro F1", alpha=0.6)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Accuracy and Macro F1 by Model and Dataset")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved accuracy comparison -> {output_path}")


def plot_ablation(tune_results_csv: Path, output_path: Path) -> None:
    if not tune_results_csv.exists():
        return

    df = pd.read_csv(tune_results_csv).sort_values("best_val_acc", ascending=False)
    if df.empty:
        return

    labels = df.apply(
        lambda r: f"lr={r['lr']}\nbs={int(r['batch_size'])}\nwd={r['weight_decay']}", axis=1
    )
    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.9), 5))
    bars = ax.bar(x, df["best_val_acc"], color="steelblue", alpha=0.85)

    for bar, val in zip(bars, df["best_val_acc"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Best Validation Accuracy")
    ax.set_title("Hyperparameter Ablation — Validation Accuracy by Configuration")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved ablation plot -> {output_path}")


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent
    results_dir = args.results_dir or (project_root / "results")
    out_dir = args.output_dir or (results_dir / "summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = find_runs(results_dir)
    if not runs:
        print(f"No completed runs found under {results_dir}")
        return

    print(f"Found {len(runs)} run(s) under {results_dir}")

    summary = build_summary_table(runs)
    if not summary.empty:
        csv_path = out_dir / "results_summary.csv"
        summary.to_csv(csv_path, index=False)
        print(f"  Saved summary table -> {csv_path}")
        print("\n" + summary.to_string(index=False))

    plot_accuracy_comparison(summary, out_dir / "accuracy_comparison.png")

    for metrics_dir in runs:
        history = load_history(metrics_dir)
        if history is None or history.empty:
            continue
        label = infer_label(metrics_dir)
        safe_label = label.replace("/", "_")
        plot_training_curves(history, label, out_dir / f"curves_{safe_label}.png")

    for tune_csv in results_dir.rglob("all_results.csv"):
        dataset_model = "_".join(tune_csv.parts[-4:-2])
        plot_ablation(tune_csv, out_dir / f"ablation_{dataset_model}.png")

    print(f"\nAll plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
