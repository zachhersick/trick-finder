"""Camera-motion estimation and shot-cut detection.

Most ski footage pans (and often zooms) to follow the rider, so raw image
height says nothing about whether the skier is in the air. Tracking the
background between frames lets us express the skier's path in a stabilised
frame, where a jump shows up as a parabola under gravity.

`CameraMotion.step(frame, person_boxes)` returns a 2x3 similarity transform
mapping *current-frame* pixel coords to *previous-frame* coords, plus whether
the frame is a hard cut (new shot). Accumulate with `accumulate()`.
"""

from __future__ import annotations

import cv2
import numpy as np

WORK_W = 480          # analyse at this width for speed
CUT_CORR = 0.55       # histogram correlation below this = new shot

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)


def _to3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0, 0, 1]])


class CameraMotion:
    def __init__(self, max_corners: int = 250):
        self.max_corners = max_corners
        self.reset()

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_hist = None

    def step(self, frame: np.ndarray, person_boxes: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
        h, w = frame.shape[:2]
        s = WORK_W / w
        small = cv2.resize(frame, (WORK_W, int(h * s)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        prev_gray, prev_hist = self.prev_gray, self.prev_hist
        self.prev_gray, self.prev_hist = gray, hist
        if prev_gray is None:
            return IDENTITY.copy(), True
        if cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_CORR:
            return IDENTITY.copy(), True

        mask = np.full(gray.shape, 255, np.uint8)
        if person_boxes is not None:
            for b in np.asarray(person_boxes, np.float32).reshape(-1, 4):
                if not np.isfinite(b).all():
                    continue
                x1, y1, x2, y2 = (b * s).astype(int)
                pad = int(0.15 * max(x2 - x1, y2 - y1))
                mask[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 0
        pts = cv2.goodFeaturesToTrack(prev_gray, self.max_corners, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 12:
            return IDENTITY.copy(), False  # featureless (sky, fresh snow): assume static
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=3)
        good = st.reshape(-1) == 1
        if good.sum() < 10:
            return IDENTITY.copy(), False
        # current -> previous
        m, inliers = cv2.estimateAffinePartial2D(nxt[good], pts[good], method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0)
        if m is None or inliers is None or inliers.sum() < 8:
            return IDENTITY.copy(), False
        m = m.astype(np.float32)
        m[:, 2] /= s  # translation back to full-resolution pixels
        scale = float(np.hypot(m[0, 0], m[1, 0]))
        rot = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
        if not (0.9 < scale < 1.1) or abs(rot) > 5:
            return IDENTITY.copy(), False   # implausible between consecutive frames
        return m, False


def accumulate(steps: np.ndarray, cuts: np.ndarray | None = None) -> np.ndarray:
    """Per-frame 2x3 maps from frame-t coords into the coords of the first frame
    of its shot. `steps[t]` maps t -> t-1; cuts restart the chain."""
    out = np.zeros((len(steps), 2, 3), np.float32)
    acc = np.eye(3)
    cuts = np.zeros(len(steps), bool) if cuts is None else cuts
    for t, (m, cut) in enumerate(zip(steps, cuts)):
        acc = np.eye(3) if (cut or t == 0) else acc @ _to3(m)
        out[t] = acc[:2]
    return out
