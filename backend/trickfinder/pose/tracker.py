"""Box geometry and the "could this be a skier?" filter used by inference/tracking.py.

Candidates are filtered:
- too small to read a pose from (< `min_h` px tall)
- "helmet-cam body": a box glued to the bottom edge and covering a big share of
  the frame is almost always the filmer's own legs or shadow, not a skier.
(A *track* glued to the bottom edge for most of ~2 s is also dropped, in
MultiTracker: helmet-cam shadows are small, so the size rule misses them.)
"""

from __future__ import annotations

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box `a` [4] against many boxes `b` [N, 4]."""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def plausible(boxes: np.ndarray, width: int, height: int, min_h: float = 40.0,
              pov_filter: bool = True) -> np.ndarray:
    """Mask of boxes that could be a skier we can analyse."""
    if len(boxes) == 0:
        return np.zeros(0, bool)
    h = boxes[:, 3] - boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    big = h >= min_h
    at_bottom = boxes[:, 3] >= 0.97 * height
    pov_body = at_bottom & ((h * w) / (width * height) > 0.12)
    return big & ~pov_body if pov_filter else big
