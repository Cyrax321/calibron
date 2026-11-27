"""End-to-end Colab T4 training, baseline comparison, export, and Hugging Face upload."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train calibron-d1-small and baselines on Minari, evaluate, and upload to HF."
    )
    parser.add_argument("--source", type=str, default="minari")
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo-id", type=str, default="Cyrax321/calibron-d1-small")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    models = ["calibron", "decision_transformer", "transformer", "mlp"]
    results: dict[str, dict] = {}

    for m in models:
        ckpt_dir = Path("checkpoints") / m
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(
            [
                py,
                "scripts/train.py",
                "--model-type",
                m,
                "--source",
                args.source,
                "--max-steps",
                str(args.max_steps),
                "--seed",
                str(args.seed),
            ]
        )
        best_ckpt = Path("checkpoints/best_model.pt")
        target_ckpt = ckpt_dir / "best_model.pt"
        if best_ckpt.exists():
            best_ckpt.replace(target_ckpt)

        eval_out = Path("runs") / f"eval_{m}.json"
        eval_cmd = [
            py,
            "scripts/evaluate.py",
            "--checkpoint",
            str(target_ckpt),
            "--source",
            args.source,
            "--output",
            str(eval_out),
        ]
        if args.source == "minari":
            eval_cmd.extend(["--env-id", "Hopper-v5", "--rollout-episodes", "10", "--target-return", "3600.0"])
        run_cmd(eval_cmd)
        with open(eval_out, "r", encoding="utf-8") as f:
            results[m] = json.load(f)

    summary_path = Path("runs/benchmark_comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved benchmark comparison to", summary_path)

    export_dir = Path("checkpoints/calibron-d1-small/hf_export")
    run_cmd(
        [
            py,
            "scripts/export.py",
            "--checkpoint",
            "checkpoints/calibron/best_model.pt",
            "--output-dir",
            str(export_dir),
            "--model-name",
            "calibron-d1-small",
        ]
    )

    if not args.skip_upload:
        if not os.environ.get("HF_TOKEN"):
            raise EnvironmentError("Set HF_TOKEN before uploading to Hugging Face Hub.")
        run_cmd(
            [
                py,
                "scripts/hf_hub.py",
                "upload",
                "--model-dir",
                str(export_dir),
                "--repo-id",
                args.repo_id,
            ]
        )


if __name__ == "__main__":
    main()
