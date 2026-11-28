"""Generate publication-quality research figures from Hugging Face / local evaluation logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def plot_training_curves(runs_dir: Path, out_dir: Path) -> None:
    models = [
        ("calibron_seed42_metrics.jsonl", "calibron-d1-small", "#1f77b4", "-"),
        ("decision_transformer_seed42_metrics.jsonl", "Decision Transformer", "#d62728", "--"),
        ("transformer_seed42_metrics.jsonl", "Lightweight Transformer", "#2ca02c", "-."),
        ("mlp_seed42_metrics.jsonl", "MLP Baseline", "#7f7f7f", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)

    for fname, label, color, ls in models:
        fpath = runs_dir / fname
        if not fpath.exists():
            continue
        rows = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        steps = [r["step"] / 1000.0 for r in rows]
        val_loss = [r["val_loss"] for r in rows]
        act_loss = [r.get("val_action_loss", r["action_loss"]) for r in rows]
        axes[0].plot(steps, val_loss, label=label, color=color, linestyle=ls, linewidth=2.0)
        axes[1].plot(steps, act_loss, label=label, color=color, linestyle=ls, linewidth=2.0)

    axes[0].set_title("Validation Total Loss vs. Training Steps", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Training Steps (thousands)")
    axes[0].set_ylabel("Validation Loss")
    _style_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].set_title("Validation Action Loss (NLL) vs. Training Steps", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Training Steps (thousands)")
    axes[1].set_ylabel("Validation Action NLL")
    _style_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_return(comp: dict, out_dir: Path) -> None:
    entries = [
        ("calibron_nano", "calibron-d1-nano (349K)", "#17becf", "D"),
        ("calibron", "calibron-d1-small (2.27M)", "#1f77b4", "o"),
        ("decision_transformer", "Decision Transformer (1.78M)", "#d62728", "s"),
        ("transformer", "Transformer (1.78M)", "#2ca02c", "^"),
        ("mlp", "MLP (70K)", "#7f7f7f", "v"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    # Left panel: Pareto frontier (log params vs return) with clean legend (no overlapping labels)
    ax = axes[0]
    for key, label, color, marker in entries:
        if key not in comp:
            continue
        d = comp[key]
        ax.errorbar(
            d["params"],
            d["rollout_mean_return"],
            yerr=d["rollout_std_return"],
            fmt=marker,
            color=color,
            markersize=8.5,
            capsize=4,
            elinewidth=1.5,
            label=label,
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(4e4, 4.5e6)
    ax.set_ylim(1000, 3900)
    ax.set_title("Pareto Frontier: Return vs. Parameter Count", fontsize=11, fontweight="bold")
    ax.set_xlabel("Trainable Parameters (log scale)")
    ax.set_ylabel("Mean Episode Return (10 eps)")
    _style_ax(ax)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

    # Right panel: Horizontal bar chart with exact Mean +- Std values (zero overlap)
    ax2 = axes[1]
    bar_order = [
        ("calibron", "calibron-d1-small", "#1f77b4"),
        ("transformer", "Transformer", "#2ca02c"),
        ("decision_transformer", "Decision Transformer", "#d62728"),
        ("calibron_nano", "calibron-d1-nano", "#17becf"),
        ("mlp", "MLP", "#7f7f7f"),
    ]
    present = [(k, lbl, c) for k, lbl, c in bar_order if k in comp]
    y_pos = np.arange(len(present))
    means = [comp[k]["rollout_mean_return"] for k, _, _ in present]
    stds = [comp[k]["rollout_std_return"] for k, _, _ in present]
    colors = [c for _, _, c in present]
    names = [lbl for _, lbl, _ in present]

    ax2.barh(y_pos, means, xerr=stds, color=colors, height=0.55, capsize=4, error_kw={"elinewidth": 1.3})
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 4450)
    ax2.set_title("Hopper-v5 Closed-Loop Rollout Return (Mean ± Std)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Episode Return")
    _style_ax(ax2)

    for i, (m, s) in enumerate(zip(means, stds)):
        ax2.text(m + s + 60, i, f"{m:.1f} ± {s:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "pareto_return_vs_params.png", bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_robustness(comp: dict, out_dir: Path) -> None:
    order = [
        ("calibron", "calibron-small", "#1f77b4"),
        ("calibron_nano", "calibron-nano", "#17becf"),
        ("decision_transformer", "DT", "#d62728"),
        ("transformer", "Transformer", "#2ca02c"),
        ("mlp", "MLP", "#7f7f7f"),
    ]
    labels = [lbl for k, lbl, _ in order if k in comp]
    colors = [c for k, _, c in order if k in comp]
    nlls = [comp[k]["nll"] for k, _, _ in order if k in comp]
    clean_mse = [comp[k]["mse"] for k, _, _ in order if k in comp]
    noisy_mse = [comp[k]["noisy_mse"] for k, _, _ in order if k in comp]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    x = np.arange(len(labels))

    bars = axes[0].bar(x, nlls, color=colors, width=0.55)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_title("Probabilistic Calibration: Gaussian NLL (Lower = Better)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Test NLL")
    _style_ax(axes[0])
    for bar, val in zip(bars, nlls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val - 0.06, f"{val:.3f}", ha="center", va="top", color="white", fontsize=8, fontweight="bold")

    w = 0.35
    axes[1].bar(x - w / 2, clean_mse, width=w, label="Clean State", color="#4c72b0")
    axes[1].bar(x + w / 2, noisy_mse, width=w, label="Gaussian Noise (sigma=0.1)", color="#dd8452")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_title("Perturbation Robustness: Clean vs. Noisy MSE", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Action MSE (Lower = Better)")
    _style_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "calibration_and_robustness.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    runs_dir = Path("runs")
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads((runs_dir / "benchmark_comparison.json").read_text(encoding="utf-8"))
    nano_path = runs_dir / "eval_calibron_nano.json"
    if nano_path.exists():
        comp["calibron_nano"] = json.loads(nano_path.read_text(encoding="utf-8"))

    plot_training_curves(runs_dir, out_dir)
    plot_pareto_return(comp, out_dir)
    plot_calibration_and_robustness(comp, out_dir)
    print("Generated figures in", out_dir)


if __name__ == "__main__":
    main()
