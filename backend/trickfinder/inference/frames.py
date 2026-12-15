"""Per-frame observations, shared by video analysis, caching and evaluation.

A `FrameObs` holds everything the analysis needs from one video frame: every
detected person (box + pose, up to K largest), the camera motion since the
previous frame, and whether a shot cut happened. Analysis computes it
frame by frame; `cache_video` stores it for a whole video so evaluation and
training can replay footage in seconds instead of re-running pose models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..features.camera import IDENTITY, CameraMotion
from ..pose.keypoints import NUM_KP

MAX_ANALYSIS_FPS = 30.0
K_PEOPLE = 4
CACHE_VERSION = 2          # v2: + per-person appearance histograms, frame count for progress
APP_BINS = (12, 8)         # hue x saturation
APP_DIM = APP_BINS[0] * APP_BINS[1]


@dataclass
class FrameObs:
    boxes: np.ndarray   # [n, 4]
    poses: np.ndarray   # [n, 26, 3]
    cam: np.ndarray     # [2, 3] maps this frame's coords -> previous frame's
    cut: bool
    app: np.ndarray | None = None   # [n, APP_DIM] clothing colour signature per person


def appearance(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Clothing colour signature per person: hue x saturation histogram of the
    torso/legs area, counting only coloured pixels (snow is white, sky is grey,
    so they mostly drop out). Jacket colour is the most stable cue we have for
    telling riders apart across a run."""
    H, W = frame.shape[:2]
    out = np.zeros((len(boxes), APP_DIM), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, np.float32)):
        bw, bh = x2 - x1, y2 - y1
        xa, xb = int(max(0, x1 + 0.2 * bw)), int(min(W, x2 - 0.2 * bw))
        ya, yb = int(max(0, y1 + 0.15 * bh)), int(min(H, y1 + 0.8 * bh))
        if xb - xa < 3 or yb - ya < 3:
            continue
        crop = frame[ya:yb, xa:xb]
        if crop.shape[0] * crop.shape[1] > 4096:   # speed: colour stats don't need full res
            f = np.sqrt(4096 / (crop.shape[0] * crop.shape[1]))
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 30)).astype(np.uint8)
        if mask.sum() < 20:
            mask = None
        hist = cv2.calcHist([hsv], [0, 1], mask, list(APP_BINS), [0, 180, 0, 256]).reshape(-1)
        out[i] = hist / max(hist.sum(), 1e-6)
    return out


def analysis_stride(fps: float) -> int:
    """Analyse at most ~30 fps; 60 fps footage costs double for no gain."""
    return max(1, int(round(fps / MAX_ANALYSIS_FPS)))


class FrameProcessor:
    def __init__(self, mode: str = "lightweight", k: int = K_PEOPLE, device: str = "cpu"):
        from ..pose.estimator import PoseEstimator

        self.est = PoseEstimator(mode, device=device)
        self.cam = CameraMotion()
        self.k = k

    def reset(self) -> None:
        self.cam.reset()

    def __call__(self, frame: np.ndarray) -> FrameObs:
        boxes, poses = self.est.detect_all(frame, self.k)
        m, cut = self.cam.step(frame, boxes)
        return FrameObs(boxes, poses, m, cut, appearance(frame, boxes))


def cache_path(data_dir: Path, video_id: str) -> Path:
    return Path(data_dir) / "cache" / f"{video_id}.npz"


def cache_ok(path: Path) -> bool:
    if not Path(path).exists():
        return False
    try:
        return int(np.load(path)["version"]) == CACHE_VERSION
    except Exception:
        return False


def cache_video(path: str, out: Path, mode: str = "lightweight", progress=None,
                device: str = "cpu") -> Path:
    """`progress(done_frames, total_frames)` is called every ~100 analysed frames."""
    cap = cv2.VideoCapture(path)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = analysis_stride(fps_src)
    total = int((cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / stride)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    proc = FrameProcessor(mode, device=device)
    B, P, M, C, T, A = [], [], [], [], [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            o = proc(frame)
            b = np.full((K_PEOPLE, 4), np.nan, np.float32); b[:len(o.boxes)] = o.boxes
            p = np.zeros((K_PEOPLE, NUM_KP, 3), np.float32); p[:len(o.poses)] = o.poses
            a = np.zeros((K_PEOPLE, APP_DIM), np.float16); a[:len(o.app)] = o.app
            B.append(b); P.append(p); M.append(o.cam); C.append(o.cut); T.append(i / fps_src); A.append(a)
            if progress and len(T) % 100 == 0:
                progress(len(T), total)
        i += 1
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(tmp, boxes=np.stack(B), poses=np.stack(P), cam=np.stack(M),
                        cut=np.array(C), t=np.array(T), app=np.stack(A), fps=fps_src / stride,
                        width=w, height=h, stride=stride, version=CACHE_VERSION)
    tmp.replace(out)   # never leave a half-written cache behind
    if progress:
        progress(len(T), len(T))
    return out


def load_cache(path: Path) -> tuple[float, int, int, np.ndarray, list[FrameObs]]:
    z = np.load(path)
    obs = []
    app = z["app"].astype(np.float32) if "app" in z else None
    for i, (b, p, m, c) in enumerate(zip(z["boxes"], z["poses"], z["cam"], z["cut"])):
        keep = np.isfinite(b).all(1)
        obs.append(FrameObs(b[keep], p[keep], m if np.isfinite(m).all() else IDENTITY, bool(c),
                            app[i][keep] if app is not None else None))
    return float(z["fps"]), int(z["width"]), int(z["height"]), z["t"], obs
