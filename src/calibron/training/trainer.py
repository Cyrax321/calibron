"""Reproducible training loop with FP16 support, checkpointing, and early stopping."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from calibron.config import ModelConfig, TrainingConfig
from calibron.training.losses import compute_loss
from calibron.utils import ExperimentTracker, get_logger


class Trainer:
    """Handles optimization, validation, checkpointing, and resume."""

    def __init__(
        self,
        model: nn.Module,
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
        device: torch.device,
        scaler_state: dict[str, Any] | None = None,
        run_name: str = "calibron_run",
    ) -> None:
        self.model = model.to(device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = device
        self.scaler_state = scaler_state
        self.logger = get_logger("trainer")
        self.tracker = ExperimentTracker(train_cfg.log_dir, run_name=run_name)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.99),
        )
        warmup_steps = max(1, int(train_cfg.max_steps * train_cfg.warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, train_cfg.max_steps - warmup_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.use_amp = train_cfg.mixed_precision and device.type == "cuda"
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.model.train()
        batch = self._move_batch(batch)
        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
            outputs = self.model(
                states=batch["states"],
                returns_to_go=batch["returns_to_go"],
                prev_actions=batch["prev_actions"],
                actions=batch["actions"],
                attention_mask=batch["attention_mask"],
            )
            loss, metrics = compute_loss(
                outputs, batch, self.train_cfg, is_discrete=self.model_cfg.is_discrete
            )

        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        self.scheduler.step()
        self.step += 1
        return metrics

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        totals: dict[str, float] = {"loss": 0.0, "action_loss": 0.0, "value_loss": 0.0, "dyn_loss": 0.0}
