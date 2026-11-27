"""Minari and Gymnasium offline trajectory dataset pipeline with leakage prevention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from calibron.config import DatasetConfig


@dataclass
class EpisodeData:
    """Single trajectory episode."""

    observations: np.ndarray  # (T, state_dim)
    actions: np.ndarray       # (T, action_dim) or (T,)
    rewards: np.ndarray       # (T,)


def compute_returns_to_go(rewards: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Compute discounted or undiscounted return-to-go for an episode."""
    rtg = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        rtg[t] = running
    return rtg


class StateScaler:
    """Feature-wise mean/std scaler fit strictly on training episodes."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> None:
        self.mean = mean
        self.std = std

    def fit(self, episodes: list[EpisodeData]) -> StateScaler:
        all_obs = np.concatenate([ep.observations for ep in episodes], axis=0)
        self.mean = all_obs.mean(axis=0).astype(np.float32)
        self.std = np.maximum(all_obs.std(axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, obs: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return obs.astype(np.float32)
        return ((obs - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> StateScaler:
        mean = None if data.get("mean") is None else np.array(data["mean"], dtype=np.float32)
        std = None if data.get("std") is None else np.array(data["std"], dtype=np.float32)
        return cls(mean=mean, std=std)


def split_episodes(
    episodes: list[EpisodeData],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[EpisodeData], list[EpisodeData], list[EpisodeData]]:
    """Split at the episode boundary to prevent temporal leakage across splits."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(episodes))
    n_train = max(1, int(len(episodes) * train_ratio))
    n_val = max(1, int(len(episodes) * val_ratio))
    if n_train + n_val >= len(episodes):
        n_train = max(1, len(episodes) - 2)
        n_val = 1

    train_eps = [episodes[i] for i in indices[:n_train]]
    val_eps = [episodes[i] for i in indices[n_train : n_train + n_val]]
    test_eps = [episodes[i] for i in indices[n_train + n_val :]]
    return train_eps, val_eps, test_eps


def load_minari_episodes(dataset_name: str, download: bool = True) -> tuple[list[EpisodeData], bool]:
    """Load episodes from Minari and return (episodes, is_discrete)."""
    import minari

    dataset = minari.load_dataset(dataset_name, download=download)
    episodes: list[EpisodeData] = []
    is_discrete = False

    for ep in dataset.iterate_episodes():
        obs = np.asarray(ep.observations, dtype=np.float32)
        actions = np.asarray(ep.actions)
        rewards = np.asarray(ep.rewards, dtype=np.float32)
        # Minari stores T+1 observations for T actions
        if len(obs) == len(actions) + 1:
            obs = obs[:-1]
        if actions.ndim == 1 and np.issubdtype(actions.dtype, np.integer):
            is_discrete = True
        episodes.append(EpisodeData(observations=obs, actions=actions, rewards=rewards))

    return episodes, is_discrete


def build_synthetic_episodes(
    num_episodes: int = 60,
    episode_len: int = 40,
    state_dim: int = 4,
    action_dim: int = 2,
    is_discrete: bool = True,
    seed: int = 42,
) -> list[EpisodeData]:
    """Generate reproducible synthetic decision trajectories for CPU tests and CI."""
    rng = np.random.default_rng(seed)
    episodes: list[EpisodeData] = []
    w_true = rng.normal(0.0, 1.0, size=(state_dim, action_dim)).astype(np.float32)

    for _ in range(num_episodes):
        obs = rng.normal(0.0, 1.0, size=(episode_len, state_dim)).astype(np.float32)
        logits = obs @ w_true
        if is_discrete:
            actions = np.argmax(logits, axis=-1).astype(np.int64)
            rewards = (actions == np.argmax(obs[:, :action_dim], axis=-1)).astype(np.float32)
        else:
            actions = np.tanh(logits).astype(np.float32)
            rewards = (-np.mean((actions - np.tanh(obs @ w_true)) ** 2, axis=-1) + 1.0).astype(
                np.float32
            )
        episodes.append(EpisodeData(observations=obs, actions=actions, rewards=rewards))
    return episodes


class TrajectoryWindowDataset(Dataset):
    """Fixed-length causal trajectory windows with return-to-go and next-step targets."""

    def __init__(
        self,
        episodes: list[EpisodeData],
        context_len: int = 20,
        return_scale: float = 1000.0,
        scaler: StateScaler | None = None,
        is_discrete: bool = False,
        action_dim: int = 3,
    ) -> None:
        self.context_len = context_len
        self.return_scale = return_scale
        self.scaler = scaler
        self.is_discrete = is_discrete
        self.action_dim = action_dim

        self.samples: list[tuple[int, int]] = []
        self.episodes: list[EpisodeData] = []
        self.rtgs: list[np.ndarray] = []

        for ep_idx, ep in enumerate(episodes):
            obs = scaler.transform(ep.observations) if scaler is not None else ep.observations
            self.episodes.append(EpisodeData(observations=obs, actions=ep.actions, rewards=ep.rewards))
            self.rtgs.append(compute_returns_to_go(ep.rewards) / max(return_scale, 1e-6))
            for end_t in range(1, len(ep.rewards) + 1):
                self.samples.append((ep_idx, end_t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, end_t = self.samples[idx]
        ep = self.episodes[ep_idx]
        rtg = self.rtgs[ep_idx]

        start_t = max(0, end_t - self.context_len)
        length = end_t - start_t
