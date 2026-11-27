"""Integration tests for training loop, overfitting check, and checkpoint resume."""

from pathlib import Path

import torch

from calibron.config import DatasetConfig, ModelConfig, TrainingConfig
from calibron.datasets import create_dataloaders
from calibron.models import build_model
from calibron.training import Trainer
from calibron.utils import set_seed


def test_single_batch_overfit_and_resume(tmp_path: Path) -> None:
    set_seed(42)
    data_cfg = DatasetConfig(source="synthetic", context_len=8, seed=42)
    train_loader, val_loader, _, scaler, meta = create_dataloaders(
        data_cfg, batch_size=16, is_discrete_override=True
    )

    model_cfg = ModelConfig(
        model_type="calibron",
        state_dim=meta["state_dim"],
        action_dim=meta["action_dim"],
        is_discrete=True,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        context_len=8,
    )
    train_cfg = TrainingConfig(
        max_steps=30,
        eval_every=15,
        save_every=30,
        learning_rate=3e-3,
        mixed_precision=False,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
    )
    model = build_model(model_cfg)
    trainer = Trainer(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=torch.device("cpu"),
        scaler_state=scaler.state_dict(),
    )

    batch = next(iter(train_loader))
    first_loss = trainer.train_step(batch)["loss"]
    for _ in range(25):
        last_loss = trainer.train_step(batch)["loss"]

    assert last_loss < first_loss

    ckpt_path = trainer.save_checkpoint(tmp_path / "ckpts" / "test.pt")
    trainer_resumed = Trainer(
        model=build_model(model_cfg),
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=torch.device("cpu"),
    )
    trainer_resumed.load_checkpoint(ckpt_path)
    assert trainer_resumed.step == trainer.step
    val_metrics = trainer_resumed.validate(val_loader)
    assert "val_loss" in val_metrics
