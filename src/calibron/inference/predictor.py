"""Production inference wrapper for local and Hugging Face Calibron checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from calibron.config import ModelConfig
from calibron.datasets import StateScaler
from calibron.models import build_model
from calibron.utils import get_device


class DecisionPredictor:
    """Loads a trained Calibron (or baseline) and predicts actions with uncertainty."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: ModelConfig,
        scaler: StateScaler | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or get_device(prefer_gpu=True)
        self.model = model.to(self.device)
        self.model.eval()
        self.config = config
        self.scaler = scaler or StateScaler()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | None = None,
    ) -> DecisionPredictor:
        dev = device or get_device(prefer_gpu=True)
        payload = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        cfg = ModelConfig.from_dict(payload["model_config"])
        model = build_model(cfg)
        model.load_state_dict(payload["model_state_dict"])
        scaler = (
            StateScaler.from_state_dict(payload["scaler_state"])
            if payload.get("scaler_state")
            else StateScaler()
        )
        return cls(model=model, config=cfg, scaler=scaler, device=dev)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: torch.device | None = None,
    ) -> DecisionPredictor:
        """Load an exported safetensors directory (compatible with Hugging Face Hub downloads)."""
        dev = device or get_device(prefer_gpu=True)
        path = Path(model_dir)
        with open(path / "config.json", "r", encoding="utf-8") as f:
