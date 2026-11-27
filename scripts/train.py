"""Train Calibron or a baseline model on Minari or synthetic datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibron.config import DatasetConfig, ModelConfig, TrainingConfig
from calibron.datasets import create_dataloaders
from calibron.models import build_model
from calibron.training import Trainer
from calibron.utils import get_device, get_logger, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Decision Intelligence model.")
    parser.add_argument("--model-config", type=str, default="configs/calibron-d1-small.yaml")
    parser.add_argument("--train-config", type=str, default="configs/training.yaml")
    parser.add_argument("--data-config", type=str, default="configs/dataset.yaml")
    parser.add_argument("--model-type", type=str, default=None)
    parser.add_argument("--source", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    logger = get_logger("train")
    model_cfg = ModelConfig.from_yaml(args.model_config)
    train_cfg = TrainingConfig.from_yaml(args.train_config)
    data_cfg = DatasetConfig.from_yaml(args.data_config)

    if args.model_type:
        model_cfg.model_type = args.model_type
    if args.source:
        data_cfg.source = args.source
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.seed is not None:
        train_cfg.seed = args.seed
        data_cfg.seed = args.seed

    set_seed(train_cfg.seed)
    device = get_device(prefer_gpu=True)

    train_loader, val_loader, _, scaler, meta = create_dataloaders(
        data_cfg, batch_size=train_cfg.batch_size
    )
    model_cfg.state_dim = meta["state_dim"]
    model_cfg.action_dim = meta["action_dim"]
    model_cfg.is_discrete = meta["is_discrete"]
    model_cfg.context_len = data_cfg.context_len

    model = build_model(model_cfg)
    logger.info(
        f"Built {model_cfg.model_type} ({model.count_parameters():,} params) on {device.type}"
    )

    trainer = Trainer(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=device,
        scaler_state=scaler.state_dict(),
        run_name=f"{model_cfg.model_type}_seed{train_cfg.seed}",
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from {args.resume} at step {trainer.step}")

    val_metrics = trainer.fit(train_loader, val_loader)
    summary_path = Path(train_cfg.checkpoint_dir) / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": model_cfg.model_type,
                "params": model.count_parameters(),
                "val_metrics": val_metrics,
                "meta": meta,
            },
            f,
            indent=2,
        )
    logger.info(f"Training complete. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
