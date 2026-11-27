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
