"""Upload or download exported Calibron models on Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from calibron.utils import get_logger


def upload_model(model_dir: str, repo_id: str, private: bool = False) -> None:
    logger = get_logger("hf_hub")
    path = Path(model_dir)
    required = ["model.safetensors", "config.json", "README.md"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing exported files in {path}: {missing}")

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(path),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload trained Calibron decision model",
    )
    logger.info(f"Uploaded {path} to https://huggingface.co/{repo_id}")


def download_model(repo_id: str, local_dir: str) -> Path:
    logger = get_logger("hf_hub")
    out = Path(snapshot_download(repo_id=repo_id, local_dir=local_dir))
    logger.info(f"Downloaded {repo_id} to {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Hugging Face Hub upload/download utility.")
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("upload")
    up.add_argument("--model-dir", required=True)
    up.add_argument("--repo-id", required=True)
    up.add_argument("--private", action="store_true")

    dl = sub.add_parser("download")
    dl.add_argument("--repo-id", required=True)
    dl.add_argument("--local-dir", required=True)

    args = parser.parse_args()
    if args.command == "upload":
        upload_model(args.model_dir, args.repo_id, private=args.private)
    elif args.command == "download":
        download_model(args.repo_id, args.local_dir)


if __name__ == "__main__":
    main()
