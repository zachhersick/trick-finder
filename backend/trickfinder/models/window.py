"""Turn a keypoint sequence + air window into the fixed-size model input.

Numpy only: shared by training (torch) and inference (onnxruntime), so the
two can never drift apart.
"""

from __future__ import annotations

import numpy as np

from ..features.kinematics import FEATURE_DIM, model_features
from ..pose.keypoints import FLIP_PAIRS

SEQ_LEN = 64
PRE_S = 0.4    # context before the air window (takeoff stance)
POST_S = 0.3   # context after it (landing stance)


def crop_bounds(n: int, fps: float, air: tuple[int, int]) -> tuple[int, int]:
    a, b = air
    return max(0, a - int(PRE_S * fps)), min(n, b + int(POST_S * fps))


def crop(kp: np.ndarray, fps: float, air: tuple[int, int]) -> np.ndarray:
    s, e = crop_bounds(len(kp), fps, air)
    return kp[s:e]


def resample(x: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    if len(x) == n:
        return x
    src = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (src - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


def make_window(kp: np.ndarray, fps: float, air: tuple[int, int],
                cam: np.ndarray | None = None) -> np.ndarray:
    """[SEQ_LEN, FEATURE_DIM] float32. `cam`: per-frame stabilisation maps (optional)."""
    s, e = crop_bounds(len(kp), fps, air)
    if e - s < 4:
        s, e = 0, len(kp)
    feats = model_features(kp[s:e], fps, None if cam is None else cam[s:e])
    out = resample(feats).astype(np.float32)
    assert out.shape == (SEQ_LEN, FEATURE_DIM)
    return out


def mirror(kp: np.ndarray, width: float) -> np.ndarray:
    """Horizontal flip of a keypoint sequence (left/right labels swapped)."""
    kp = kp.copy()
    kp[..., 0] = width - kp[..., 0]
    for a, b in FLIP_PAIRS:
        kp[:, [a, b]] = kp[:, [b, a]]
    return kp
