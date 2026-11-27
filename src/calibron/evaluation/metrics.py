"""Evaluation metrics for predictive accuracy, calibration, latency, and robustness."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error for discrete probability predictions."""
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == targets).astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = max(len(targets), 1)
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop = np.sum(in_bin) / n_total
        if prop > 0:
            ece += abs(float(np.mean(accuracies[in_bin])) - float(np.mean(confidences[in_bin]))) * prop
    return float(ece)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_discrete: bool,
) -> dict[str, float]:
    """Evaluate action accuracy/MSE, NLL, uncertainty, and ECE on a DataLoader."""
    model.eval()
    model.to(device)

    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_uncertainties: list[np.ndarray] = []
    nll_values: list[float] = []

    for batch in loader:
        states = batch["states"].to(device)
        rtg = batch["returns_to_go"].to(device)
        prev_a = batch["prev_actions"].to(device)
        actions = batch["actions"].to(device)
        mask = batch["attention_mask"].to(device)

        out = model(states, rtg, prev_a, actions=actions, attention_mask=mask)

        # Evaluate on the final valid timestep of each window
        if is_discrete:
            probs = out["probs"][:, -1, :].cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            targs = actions[:, -1].cpu().numpy()
            all_probs.append(probs)
            all_preds.append(preds)
            all_targets.append(targs)
            nll = -np.log(np.clip(probs[np.arange(len(targs)), targs], 1e-8, 1.0))
            nll_values.extend(nll.tolist())
        else:
            mean = out["action_mean"][:, -1, :]
            log_std = out["action_log_std"][:, -1, :]
            targ = actions[:, -1, :]
            var = torch.exp(2.0 * log_std)
            nll = 0.5 * (((targ - mean) ** 2) / var + 2.0 * log_std).mean(dim=-1)
            nll_values.extend(nll.cpu().numpy().tolist())
            all_preds.append(mean.cpu().numpy())
            all_targets.append(targ.cpu().numpy())

        all_uncertainties.append(out["uncertainty"][:, -1].cpu().numpy())

    unc = np.concatenate(all_uncertainties, axis=0)
    preds_arr = np.concatenate(all_preds, axis=0)
    targs_arr = np.concatenate(all_targets, axis=0)

    results: dict[str, float] = {
        "nll": float(np.mean(nll_values)) if nll_values else 0.0,
        "mean_uncertainty": float(np.mean(unc)),
    }
    if is_discrete:
        probs_arr = np.concatenate(all_probs, axis=0)
        results["accuracy"] = float(np.mean(preds_arr == targs_arr))
        results["ece"] = compute_ece(probs_arr, targs_arr)
    else:
        results["mse"] = float(np.mean((preds_arr - targs_arr) ** 2))
        results["mae"] = float(np.mean(np.abs(preds_arr - targs_arr)))

    return results


@torch.no_grad()
def evaluate_perturbation_robustness(
