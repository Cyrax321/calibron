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
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_discrete: bool,
    noise_std: float = 0.1,
    seed: int = 42,
) -> dict[str, float]:
    """Measure prediction degradation and uncertainty shift under state noise."""
    model.eval()
    model.to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    clean_metrics = evaluate_model(model, loader, device, is_discrete)
    noisy_unc: list[float] = []
    noisy_errors: list[float] = []

    for batch in loader:
        noise = torch.randn(batch["states"].shape, generator=gen) * noise_std
        states = (batch["states"] + noise).to(device)
        rtg = batch["returns_to_go"].to(device)
        prev_a = batch["prev_actions"].to(device)
        actions = batch["actions"].to(device)

        out = model(states, rtg, prev_a)
        noisy_unc.extend(out["uncertainty"][:, -1].cpu().numpy().tolist())
        if is_discrete:
            preds = torch.argmax(out["probs"][:, -1, :], dim=-1)
            noisy_errors.extend((preds == actions[:, -1]).float().cpu().numpy().tolist())
        else:
            mse = ((out["action_mean"][:, -1, :] - actions[:, -1, :]) ** 2).mean(dim=-1)
            noisy_errors.extend(mse.cpu().numpy().tolist())

    key = "noisy_accuracy" if is_discrete else "noisy_mse"
    return {
        **clean_metrics,
        key: float(np.mean(noisy_errors)) if noisy_errors else 0.0,
        "noisy_uncertainty": float(np.mean(noisy_unc)) if noisy_unc else 0.0,
    }


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    state_dim: int,
    action_dim: int,
    context_len: int,
    is_discrete: bool,
    device: torch.device,
    n_warmup: int = 10,
    n_iters: int = 50,
) -> dict[str, Any]:
    """Benchmark median single-window inference latency in milliseconds."""
    model.eval()
    model.to(device)

    states = torch.randn(1, context_len, state_dim, device=device)
    rtg = torch.ones(1, context_len, 1, device=device)
    prev_a = (
        torch.zeros(1, context_len, dtype=torch.long, device=device)
        if is_discrete
        else torch.zeros(1, context_len, action_dim, device=device)
    )

    for _ in range(n_warmup):
        _ = model(states, rtg, prev_a)

    latencies_ms: list[float] = []
    for _ in range(n_iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(states, rtg, prev_a)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_latency_ms": float(np.median(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "device": device.type,
    }


@torch.no_grad()
def evaluate_rollout(
    model: nn.Module,
    env_id: str,
    state_dim: int,
    action_dim: int,
    context_len: int,
    is_discrete: bool,
    device: torch.device,
    scaler: Any | None = None,
    n_episodes: int = 10,
    target_return: float = 3600.0,
    return_scale: float = 1000.0,
    seed: int = 42,
) -> dict[str, float]:
    """Run closed-loop rollouts in a Gymnasium environment and report episode returns."""
    import gymnasium as gym

    model.eval()
    model.to(device)
    env = gym.make(env_id)

    episode_returns: list[float] = []
    episode_lengths: list[int] = []

    try:
        for ep_idx in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep_idx)
            done = False
            ep_return = 0.0
            ep_len = 0

            obs_buf: list[np.ndarray] = []
            rtg_buf: list[float] = []
            prev_act_buf: list[Any] = []
            cur_rtg = target_return / max(return_scale, 1e-6)
            last_action: Any = action_dim if is_discrete else np.zeros(action_dim, dtype=np.float32)

            while not done:
                obs_arr = np.asarray(obs, dtype=np.float32)
                if scaler is not None:
                    obs_arr = scaler.transform(obs_arr)
                obs_buf.append(obs_arr)
                rtg_buf.append(cur_rtg)
                prev_act_buf.append(last_action)

                win_s = np.stack(obs_buf[-context_len:], axis=0)
                win_r = np.array(rtg_buf[-context_len:], dtype=np.float32).reshape(1, -1, 1)
                s_t = torch.from_numpy(win_s).unsqueeze(0).to(device)
                r_t = torch.from_numpy(win_r).to(device)

                if is_discrete:
                    win_pa = np.array(prev_act_buf[-context_len:], dtype=np.int64)
                    pa_t = torch.from_numpy(win_pa).unsqueeze(0).to(device)
                    out = model(s_t, r_t, pa_t)
                    action = int(torch.argmax(out["probs"][0, -1], dim=-1).item())
                    env_action: Any = action
                    last_action = action
                else:
                    win_pa = np.stack(prev_act_buf[-context_len:], axis=0)
                    pa_t = torch.from_numpy(win_pa).unsqueeze(0).to(device)
                    out = model(s_t, r_t, pa_t)
                    action_vec = out["action_mean"][0, -1].cpu().numpy().astype(np.float32)
                    if hasattr(env.action_space, "low") and hasattr(env.action_space, "high"):
                        action_vec = np.clip(action_vec, env.action_space.low, env.action_space.high)
                    env_action = action_vec
                    last_action = action_vec

                obs, reward, terminated, truncated, _ = env.step(env_action)
                done = bool(terminated or truncated)
                ep_return += float(reward)
                ep_len += 1
                cur_rtg -= float(reward) / max(return_scale, 1e-6)

            episode_returns.append(ep_return)
            episode_lengths.append(ep_len)
    finally:
        env.close()

    return {
        "rollout_mean_return": float(np.mean(episode_returns)),
        "rollout_std_return": float(np.std(episode_returns)),
        "rollout_mean_length": float(np.mean(episode_lengths)),
        "rollout_episodes": float(n_episodes),
    }
