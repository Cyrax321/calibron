"""Evaluate a trained checkpoint on accuracy/MSE, calibration, latency, and noise robustness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibron.config import DatasetConfig
from calibron.datasets import create_dataloaders
from calibron.evaluation import (
    evaluate_perturbation_robustness,
    evaluate_rollout,
    measure_inference_latency,
)
from calibron.inference import DecisionPredictor
from calibron.utils import get_device, get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Decision Intelligence model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-config", type=str, default="configs/dataset.yaml")
    parser.add_argument("--source", type=str, default=None)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--env-id", type=str, default=None, help="Optional Gymnasium env ID for closed-loop rollout")
    parser.add_argument("--rollout-episodes", type=int, default=10)
    parser.add_argument("--target-return", type=float, default=3600.0)
    parser.add_argument("--output", type=str, default="runs/eval_results.json")
    args = parser.parse_args()

    logger = get_logger("evaluate")
    device = get_device(prefer_gpu=True)
    predictor = DecisionPredictor.from_checkpoint(args.checkpoint, device=device)

    data_cfg = DatasetConfig.from_yaml(args.data_config)
    if args.source:
        data_cfg.source = args.source
    _, _, test_loader, _, _ = create_dataloaders(data_cfg, batch_size=64)

    metrics = evaluate_perturbation_robustness(
        predictor.model,
        test_loader,
        device=device,
        is_discrete=predictor.config.is_discrete,
        noise_std=args.noise_std,
    )
    latency = measure_inference_latency(
        predictor.model,
        state_dim=predictor.config.state_dim,
        action_dim=predictor.config.action_dim,
        context_len=predictor.config.context_len,
        is_discrete=predictor.config.is_discrete,
        device=device,
    )
    results = {
        "model_type": predictor.config.model_type,
        "params": predictor.model.count_parameters(),
        **metrics,
        **latency,
    }
    if args.env_id:
        rollout = evaluate_rollout(
            predictor.model,
            env_id=args.env_id,
            state_dim=predictor.config.state_dim,
            action_dim=predictor.config.action_dim,
            context_len=predictor.config.context_len,
            is_discrete=predictor.config.is_discrete,
            device=device,
            scaler=predictor.scaler,
            n_episodes=args.rollout_episodes,
            target_return=args.target_return,
            return_scale=data_cfg.return_scale,
        )
        results.update(rollout)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Evaluation results saved to {out_path}: {results}")


if __name__ == "__main__":
    main()
