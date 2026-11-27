"""Unit tests for dataset splitting, leakage prevention, and windowing."""

import numpy as np

from calibron.config import DatasetConfig
from calibron.datasets import (
    StateScaler,
    build_synthetic_episodes,
    compute_returns_to_go,
    create_dataloaders,
    split_episodes,
)


def test_compute_returns_to_go() -> None:
    rewards = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    rtg = compute_returns_to_go(rewards, gamma=1.0)
    np.testing.assert_allclose(rtg, np.array([6.0, 5.0, 3.0], dtype=np.float32))


def test_episode_split_and_scaler_fit_only_on_train() -> None:
    episodes = build_synthetic_episodes(num_episodes=20, episode_len=15, is_discrete=True, seed=7)
    train_eps, val_eps, test_eps = split_episodes(episodes, 0.7, 0.15, seed=7)
    assert len(train_eps) + len(val_eps) + len(test_eps) == 20

    scaler = StateScaler().fit(train_eps)
    transformed = scaler.transform(val_eps[0].observations)
    assert transformed.shape == val_eps[0].observations.shape


def test_create_dataloaders_synthetic() -> None:
    cfg = DatasetConfig(source="synthetic", context_len=8, seed=12)
    train_loader, val_loader, test_loader, _, meta = create_dataloaders(cfg, batch_size=16)
    batch = next(iter(train_loader))
    assert batch["states"].shape == (16, 8, meta["state_dim"])
    assert batch["attention_mask"].shape == (16, 8)
    assert len(val_loader) > 0
    assert len(test_loader) > 0
