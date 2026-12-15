"""Pick the best available predictor: trained ONNX model, else heuristics."""

from __future__ import annotations

import logging

from ..store import MODELS_DIR
from .heuristics import HeuristicPredictor

log = logging.getLogger(__name__)
MODEL_PATH = MODELS_DIR / "trick_temporal.onnx"


def load_predictor():
    if MODEL_PATH.exists():
        try:
            from .model_predictor import OnnxPredictor
            return OnnxPredictor(MODEL_PATH)
        except Exception as exc:  # broken export should not take the app down
            log.warning("could not load %s (%s); using heuristics", MODEL_PATH, exc)
    return HeuristicPredictor()
