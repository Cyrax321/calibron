"""Integration tests for safetensors export, evaluation, and DecisionPredictor."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from calibron.config import DatasetConfig, ModelConfig
from calibron.datasets import StateScaler, create_dataloaders
from calibron.evaluation import (
    evaluate_perturbation_robustness,
    evaluate_rollout,
    measure_inference_latency,
)
from calibron.inference import DecisionPredictor
from calibron.models import build_model


def test_export_and_predictor_roundtrip(tmp_path: Path) -> None:
    cfg = ModelConfig(
        model_type="calibron",
        state_dim=4,
        action_dim=2,
        is_discrete=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        context_len=8,
    )
    model = build_model(cfg)
    scaler = StateScaler(mean=np.zeros(4, dtype=np.float32), std=np.ones(4, dtype=np.float32))

    export_dir = tmp_path / "hf_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(export_dir / "model.safetensors"))

    import json

    with open(export_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f)
    with open(export_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler.state_dict(), f)

    predictor = DecisionPredictor.from_pretrained(export_dir, device=torch.device("cpu"))
    res = predictor.predict(
        states=np.zeros((6, 4), dtype=np.float32),
        returns_to_go=np.ones((6, 1), dtype=np.float32),
    )
    assert res["action"] in (0, 1)
    assert len(res["probs"]) == 2
    assert res["uncertainty"] >= 0.0


def test_evaluation_and_latency_helpers() -> None:
    data_cfg = DatasetConfig(source="synthetic", context_len=8, seed=9)
    _, _, test_loader, _, meta = create_dataloaders(data_cfg, batch_size=16, is_discrete_override=False)
    cfg = ModelConfig(
        model_type="calibron",
        state_dim=meta["state_dim"],
        action_dim=meta["action_dim"],
        is_discrete=False,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        context_len=8,
    )
    model = build_model(cfg)
    rob = evaluate_perturbation_robustness(model, test_loader, torch.device("cpu"), is_discrete=False)
    assert "mse" in rob and "noisy_mse" in rob
    lat = measure_inference_latency(
        model, cfg.state_dim, cfg.action_dim, cfg.context_len, False, torch.device("cpu"), n_warmup=2, n_iters=5
    )
    assert lat["median_latency_ms"] > 0.0


def test_evaluate_rollout_cartpole() -> None:
    cfg = ModelConfig(
        model_type="calibron",
        state_dim=4,
        action_dim=2,
        is_discrete=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        context_len=8,
    )
    model = build_model(cfg)
    rollout = evaluate_rollout(
        model,
        env_id="CartPole-v1",
        state_dim=4,
        action_dim=2,
        context_len=8,
        is_discrete=True,
        device=torch.device("cpu"),
        n_episodes=2,
        target_return=200.0,
    )
    assert "rollout_mean_return" in rollout
    assert rollout["rollout_episodes"] == 2.0
