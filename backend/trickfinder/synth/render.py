"""Draw a synthetic clip as video frames (stick skier on a snowy backdrop).

Used by the "synthetic" demo source so the dashboard can be exercised without
any real footage, and for eyeballing the generator.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..pose.keypoints import EDGE_IDX, K
from .skier import SynthClip

BG_TOP = (236, 232, 226)    # BGR, pale sky
BG_BOTTOM = (250, 248, 246)
INK = (66, 52, 40)


def background(width: int, height: int) -> np.ndarray:
    ramp = np.linspace(0, 1, height)[:, None, None]
    img = (np.array(BG_TOP) * (1 - ramp) + np.array(BG_BOTTOM) * ramp).astype(np.uint8)
    return np.repeat(img, width, axis=1)


def draw_frame(clip: SynthClip, i: int, bg: np.ndarray | None = None) -> np.ndarray:
    img = (bg if bg is not None else background(clip.width, clip.height)).copy()
    kp = clip.kp[i]
    pts = kp[:, :2].astype(int)
    scale = max(2, int(np.ptp(kp[:, 1]) / 60))
    for a, b in EDGE_IDX:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), INK, scale + 1, cv2.LINE_AA)
    cv2.circle(img, tuple(pts[K["head"]]), scale * 4, INK, -1, cv2.LINE_AA)
    # Skis: a line through each foot along heel -> toe.
    for side in ("l", "r"):
        heel, toe = kp[K[f"{side}_heel"], :2], kp[K[f"{side}_big_toe"], :2]
        d = toe - heel
        n = np.linalg.norm(d) + 1e-6
        d = d / n * max(n, 8) * 4.5
        mid = (heel + toe) / 2
        cv2.line(img, tuple((mid - d * 0.45).astype(int)), tuple((mid + d * 0.55).astype(int)),
                 (40, 40, 40), scale + 1, cv2.LINE_AA)
    return img
