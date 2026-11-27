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
            cfg = ModelConfig.from_dict(json.load(f))
        model = build_model(cfg)
        weights = load_file(str(path / "model.safetensors"), device=str(dev))
        model.load_state_dict(weights)

        scaler_path = path / "scaler.json"
        if scaler_path.exists():
            with open(scaler_path, "r", encoding="utf-8") as f:
                scaler = StateScaler.from_state_dict(json.load(f))
        else:
            scaler = StateScaler()
        return cls(model=model, config=cfg, scaler=scaler, device=dev)

    @torch.no_grad()
    def predict(
        self,
        states: np.ndarray,
        returns_to_go: np.ndarray,
        prev_actions: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Predict action and uncertainty for a single trajectory window (T, state_dim)."""
        if states.ndim == 2:
            states_norm = self.scaler.transform(states)
            s_t = torch.from_numpy(states_norm).unsqueeze(0).to(self.device)
            r_t = torch.from_numpy(returns_to_go.astype(np.float32)).reshape(1, -1, 1).to(self.device)
            if prev_actions is None:
                if self.config.is_discrete:
                    pa_t = torch.full(
                        (1, states.shape[0]), self.config.action_dim, dtype=torch.long, device=self.device
                    )
                else:
                    pa_t = torch.zeros(1, states.shape[0], self.config.action_dim, device=self.device)
            else:
                pa_t = torch.from_numpy(prev_actions).unsqueeze(0).to(self.device)
        else:
            raise ValueError(f"Expected 2D states (T, state_dim), got shape {states.shape}")

        out = self.model(s_t, r_t, pa_t)
        if self.config.is_discrete:
            probs = out["probs"][0, -1].cpu().numpy()
            action = int(np.argmax(probs))
            return {
                "action": action,
                "probs": probs.tolist(),
                "uncertainty": float(out["uncertainty"][0, -1].item()),
            }
        action_vec = out["action_mean"][0, -1].cpu().numpy()
        return {
            "action": action_vec.tolist(),
            "uncertainty": float(out["uncertainty"][0, -1].item()),
        }
