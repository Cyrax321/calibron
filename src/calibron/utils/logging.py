"""Structured console logging and JSONL experiment metric tracking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


def get_logger(name: str = "calibron", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class ExperimentTracker:
    """Append-only JSONL metric logger for reproducible experiment runs."""

    def __init__(self, log_dir: str | Path, run_name: str = "run") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / f"{run_name}_metrics.jsonl"

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        record = {"step": step, **metrics}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.metrics_path.exists():
            return []
        with open(self.metrics_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
