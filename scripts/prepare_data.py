"""Prepare, validate, and summarize Minari or synthetic datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibron.config import DatasetConfig
from calibron.datasets import create_dataloaders
from calibron.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare decision intelligence dataset splits.")
    parser.add_argument("--config", type=str, default="configs/dataset.yaml")
    parser.add_argument("--source", type=str, default=None, help="Override source: minari or synthetic")
    parser.add_argument("--dataset", type=str, default=None, help="Override Minari dataset name")
    args = parser.parse_args()

    logger = get_logger("prepare_data")
    cfg = DatasetConfig.from_yaml(args.config)
    if args.source:
        cfg.source = args.source
    if args.dataset:
        cfg.dataset_name = args.dataset

    _, _, _, scaler, meta = create_dataloaders(cfg, batch_size=64)
    out_dir = Path(cfg.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg.to_dict(), "meta": meta, "scaler": scaler.state_dict()}, f, indent=2)

    logger.info(f"Prepared dataset metadata at {out_dir / 'dataset_meta.json'}: {meta}")


if __name__ == "__main__":
    main()
