"""Reproducible training loop with FP16 support, checkpointing, and early stopping."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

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
        prev_scale = self.grad_scaler.get_scale()
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        if self.grad_scaler.get_scale() >= prev_scale:
            self.scheduler.step()
        self.step += 1
        return metrics

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        totals: dict[str, float] = {"loss": 0.0, "action_loss": 0.0, "value_loss": 0.0, "dyn_loss": 0.0}
        n_batches = 0
        max_b = self.train_cfg.max_val_batches
        for batch in val_loader:
            batch = self._move_batch(batch)
            outputs = self.model(
                states=batch["states"],
                returns_to_go=batch["returns_to_go"],
                prev_actions=batch["prev_actions"],
                actions=batch["actions"],
                attention_mask=batch["attention_mask"],
            )
            _, metrics = compute_loss(
                outputs, batch, self.train_cfg, is_discrete=self.model_cfg.is_discrete
            )
            for k, v in metrics.items():
                totals[k] += v
            n_batches += 1
            if max_b > 0 and n_batches >= max_b:
                break
        if n_batches == 0:
            return totals
        return {f"val_{k}": v / n_batches for k, v in totals.items()}

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "model_config": self.model_cfg.to_dict(),
            "training_config": self.train_cfg.to_dict(),
            "scaler_state": self.scaler_state,
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        self.step = int(payload.get("step", 0))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, float]:
        ckpt_dir = Path(self.train_cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_val: dict[str, float] = {}
        t_start = time.perf_counter()

        pbar = tqdm(
            total=self.train_cfg.max_steps,
            initial=self.step,
            desc=f"train:{self.model_cfg.model_type}",
            dynamic_ncols=True,
        )

        try:
            while self.step < self.train_cfg.max_steps:
                for batch in train_loader:
                    train_metrics = self.train_step(batch)
                    pbar.update(1)

                    if self.step % self.train_cfg.log_every == 0 or self.step == 1:
                        elapsed = max(time.perf_counter() - t_start, 1e-6)
                        sps = self.step / elapsed
                        eta_min = (self.train_cfg.max_steps - self.step) / max(sps, 1e-6) / 60.0
                        pbar.set_postfix(
                            loss=f"{train_metrics['loss']:.4f}",
                            act=f"{train_metrics['action_loss']:.4f}",
                            best_val=f"{self.best_val_loss:.4f}",
                            eta=f"{eta_min:.1f}m",
                        )

                    if self.step % self.train_cfg.eval_every == 0 or self.step == self.train_cfg.max_steps:
                        last_val = self.validate(val_loader)
                        self.tracker.log(self.step, {**train_metrics, **last_val})
                        val_loss = last_val.get("val_loss", float("inf"))
                        if val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            self.patience_counter = 0
                            self.save_checkpoint(ckpt_dir / "best_model.pt")
                        else:
                            self.patience_counter += 1

                        self.logger.info(
                            f"[{self.model_cfg.model_type}] step={self.step}/{self.train_cfg.max_steps} "
                            f"train_loss={train_metrics['loss']:.4f} act_loss={train_metrics['action_loss']:.4f} "
                            f"val_loss={val_loss:.4f} best_val={self.best_val_loss:.4f}"
                        )

                        if self.patience_counter >= self.train_cfg.early_stopping_patience:
                            self.logger.info(f"Early stopping triggered at step {self.step}")
                            return last_val

                    if self.step % self.train_cfg.save_every == 0:
                        self.save_checkpoint(ckpt_dir / f"step_{self.step}.pt")

                    if self.step >= self.train_cfg.max_steps:
                        break
        finally:
            pbar.close()

        self.save_checkpoint(ckpt_dir / "last_model.pt")
        return last_val
