"""Example inference script using a trained or exported Calibron checkpoint."""

from __future__ import annotations

import numpy as np

from calibron.config import ModelConfig
from calibron.inference import DecisionPredictor
from calibron.models import build_model


def main() -> None:
    cfg = ModelConfig(model_type="calibron", state_dim=11, action_dim=3, is_discrete=False)
    model = build_model(cfg)
    predictor = DecisionPredictor(model=model, config=cfg)

    states = np.zeros((10, 11), dtype=np.float32)
    returns_to_go = np.ones((10, 1), dtype=np.float32)
    output = predictor.predict(states=states, returns_to_go=returns_to_go)
    print("Predicted action & uncertainty:", output)


if __name__ == "__main__":
    main()
