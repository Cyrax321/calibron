"""Typed configuration dataclasses with YAML serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Architecture configuration for Calibron and baseline models."""

    model_type: str = "calibron"
    state_dim: int = 11
    action_dim: int = 3
    is_discrete: bool = False
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    context_len: int = 20
    dropout: float = 0.1
    capacity_ratio: float = 0.5
    use_gating: bool = True
    use_adaptive_depth: bool = True
    use_expectile: bool = True
    use_dynamics: bool = True
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


@dataclass
class TrainingConfig:
    """Optimization and training loop configuration."""

    seed: int = 42
    batch_size: int = 128
    max_steps: int = 50000
    eval_every: int = 1000
    log_every: int = 250
    max_val_batches: int = 150
    save_every: int = 5000
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    mixed_precision: bool = True
    gamma: float = 0.99
    expectile_tau: float = 0.7
    awr_beta: float = 1.0
    awr_max_weight: float = 10.0
    lambda_value: float = 0.05
    lambda_dyn: float = 0.1
    lambda_router: float = 0.01
    early_stopping_patience: int = 25
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "runs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})


@dataclass
class DatasetConfig:
    """Dataset loading, splitting, and normalization configuration."""

    dataset_name: str = "mujoco/hopper/medium-v0"
    source: str = "minari"
    context_len: int = 20
    return_scale: float = 1000.0
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    normalize_states: bool = True
    seed: int = 42
    cache_dir: str = "data/processed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DatasetConfig:
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})


@dataclass
class ExperimentConfig:
    """Top-level experiment bundle."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "training": self.training.to_dict(),
            "dataset": self.dataset.to_dict(),
        }
