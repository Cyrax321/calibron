"""Export a trained checkpoint to Hugging Face-ready safetensors + config + model card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file

from calibron.inference import DecisionPredictor
from calibron.utils import get_logger


MODEL_CARD_TEMPLATE = """---
license: agpl-3.0
tags:
  - decision-intelligence
  - offline-rl
  - pytorch
  - calibron
  - calibron-d1
library_name: decision-model
---

# {model_name} (Calibron Decision Family)

**`{model_name}`** is part of the **Calibron (`calibron-d1`)** family of compact, uncertainty-aware decision models built on the Calibrated Adaptive Decision Engine (`Calibron`) architecture.

## Model Details
- **Family Tier:** `{model_name}`
- **Architecture:** `{model_type}` (`d_model={d_model}`, `n_layers={n_layers}`, `n_heads={n_heads}`, `context_len={context_len}`)
- **Parameters:** {params:,}
- **Discrete Action Space:** {is_discrete}
- **Training Steps Completed:** {step}
- **Best Validation Loss:** {best_val_loss:.6f}

## Usage

```python
from calibron.inference import DecisionPredictor
import numpy as np

predictor = DecisionPredictor.from_pretrained("path/to/exported_dir")
states = np.zeros((10, {state_dim}), dtype=np.float32)
rtg = np.ones((10, 1), dtype=np.float32)
result = predictor.predict(states, rtg)
print(result)
```

## Limitations
- Trained on offline trajectory benchmarks; out-of-distribution generalization depends on dataset coverage.
- Should not be deployed in safety-critical loops without domain-specific validation.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to safetensors format.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="checkpoints/calibron-d1-small/hf_export")
    parser.add_argument("--model-name", type=str, default="calibron-d1-small")
    args = parser.parse_args()

    logger = get_logger("export")
    import torch

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    predictor = DecisionPredictor.from_checkpoint(args.checkpoint, device=torch.device("cpu"))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_file(predictor.model.state_dict(), str(out_dir / "model.safetensors"))
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(predictor.config.to_dict(), f, indent=2)
    with open(out_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(predictor.scaler.state_dict(), f, indent=2)

    card = MODEL_CARD_TEMPLATE.format(
        model_name=args.model_name,
        model_type=predictor.config.model_type,
        d_model=predictor.config.d_model,
        n_layers=predictor.config.n_layers,
        n_heads=predictor.config.n_heads,
        context_len=predictor.config.context_len,
        params=predictor.model.count_parameters(),
        is_discrete=predictor.config.is_discrete,
        step=int(payload.get("step", 0)),
        best_val_loss=float(payload.get("best_val_loss", float("inf"))),
        state_dim=predictor.config.state_dim,
    )
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(card)

    logger.info(f"Exported model artifacts to {out_dir}")


if __name__ == "__main__":
    main()
