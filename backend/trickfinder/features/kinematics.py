"""Per-frame body signals derived from 2D keypoints.

Everything here is camera-agnostic where it can be: lengths are in body units
(pixels-per-metre estimated from the skeleton) and "sideways" is measured
perpendicular to the torso, not along the image x axis, so a backflip filmed
side-on does not look like a spin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..pose.keypoints import K, NUM_KP

CONF_MIN = 0.3


@dataclass
class BodySignals:
    px_per_m: np.ndarray   # [T]
    hip: np.ndarray        # [T, 2] image coords
    hip_stab: np.ndarray   # [T, 2] camera-stabilised coords (== hip when no camera info)
    up: np.ndarray         # [T, 2] unit hip->neck in image
    yaw: np.ndarray        # [T] accumulated heading (rad), camera-relative, reliable frames only
    yaw_quality: np.ndarray  # [T] 0..1, how readable the heading was (0 on unreliable frames)
    torso: np.ndarray      # [T] accumulated image-plane torso angle (rad), reliable frames only
    inverted: np.ndarray   # [T] bool, head below hips (reliable frames only)
    hand_foot: np.ndarray  # [T, 2, 2] min distance (m) wrist(l,r) -> foot(l,r)
    reliable: np.ndarray   # [T] bool: skeleton big and confident enough to read rotation from


MIN_BODY_PX = 60.0     # skeletons shorter than this are too small to read rotation
MIN_MEAN_CONF = 0.35
MAX_STEP_DEG = 45.0    # per-frame heading change above this is a tracking glitch


def fix_lr_swaps(kp: np.ndarray, ratio: float = 0.45) -> np.ndarray:
    """Undo frames where the pose model swapped left/right labels.

    Pose models often flip L/R when the skier faces away. Compared on skeleton
    *shape* (each frame's translation removed), a mislabelled frame matches the
    previous, already-corrected frame far better when its L/R joints are
    swapped back. Conservative on purpose (`ratio`): a missed swap only costs a
    yaw step that `_accumulate_angle` clamps anyway, a wrong swap costs more.
    """
    from ..pose.keypoints import FLIP_PAIRS

    kp = kp.copy()
    if len(kp) < 2:
        return kp
    A = np.array([a for a, _ in FLIP_PAIRS]); B = np.array([b for _, b in FLIP_PAIRS])
    conf = kp[:, :, 2]
    centre = (kp[:, :, :2] * conf[..., None]).sum(1) / np.maximum(conf.sum(1), 1e-6)[:, None]
    shape = kp[:, :, :2] - centre[:, None, :]
    for t in range(1, len(kp)):
        w = np.minimum(np.minimum(conf[t - 1, A], conf[t, A]), np.minimum(conf[t - 1, B], conf[t, B]))
        if w.sum() < 1.0:
            continue
        p, c = shape[t - 1], shape[t]
        same = ((np.linalg.norm(c[A] - p[A], axis=1) + np.linalg.norm(c[B] - p[B], axis=1)) * w).sum()
        swap = ((np.linalg.norm(c[B] - p[A], axis=1) + np.linalg.norm(c[A] - p[B], axis=1)) * w).sum()
        if swap < ratio * same and same / w.sum() > 0.05 * (np.ptp(c[:, 1]) + 1e-6):
            for arr in (kp, shape):
                arr[t, A], arr[t, B] = arr[t, B].copy(), arr[t, A].copy()
            conf = kp[:, :, 2]
    return kp


def frame_reliable(kp: np.ndarray) -> np.ndarray:
    """[T] bool: skeleton tall and confident enough to read body orientation."""
    conf = kp[:, :, 2]
    ys = np.where(conf >= CONF_MIN, kp[:, :, 1], np.nan)
    xs = np.where(conf >= CONF_MIN, kp[:, :, 0], np.nan)
    import warnings

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)   # frames with no confident joints
        size = np.fmax(np.nanmax(ys, 1) - np.nanmin(ys, 1), np.nanmax(xs, 1) - np.nanmin(xs, 1))
    size = np.nan_to_num(size)
    return (size >= MIN_BODY_PX) & (conf.mean(1) >= MIN_MEAN_CONF)


def _accumulate_angle(angle: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Sum wrapped per-frame changes, only between frames that are both readable."""
    d = np.angle(np.exp(1j * np.diff(angle)))
    d = np.where(ok[1:] & ok[:-1] & (np.abs(d) < np.radians(MAX_STEP_DEG)), d, 0.0)
    return np.concatenate([[0.0], np.cumsum(d)])


def fill_gaps(kp: np.ndarray) -> np.ndarray:
    """Interpolate low-confidence joints over time so signals stay continuous."""
    kp = kp.copy()
    valid_all = kp[:, :, 2] >= CONF_MIN
    if valid_all.all():
        return kp
    idx = np.arange(len(kp))
    for j in np.where(~valid_all.all(0))[0]:
        valid = valid_all[:, j]
        if not valid.any():
            continue
        for c in (0, 1):
            kp[~valid, j, c] = np.interp(idx[~valid], idx[valid], kp[valid, j, c])
    return kp


def _rolling_quantile(x: np.ndarray, w: int, q: float) -> np.ndarray:
    h = w // 2
    pad = np.pad(x, (h, h), mode="edge")
    return np.quantile(np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1), q, axis=1)


def smooth(x: np.ndarray, w: int = 5) -> np.ndarray:
    if len(x) < 3 or w <= 1:
        return x
    k = np.ones(w) / w
    pad = np.pad(x, [(w // 2, w // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    if x.ndim == 1:
        return np.convolve(pad, k, mode="valid")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def px_per_metre(kp: np.ndarray, fps: float) -> np.ndarray:
    """Body scale. Uses limb lengths (robust to tucks and inversions)."""
    segs = [("l_shoulder", "l_hip", 0.47), ("r_shoulder", "r_hip", 0.47),
            ("l_hip", "l_knee", 0.43), ("r_hip", "r_knee", 0.43),
            ("l_knee", "l_ankle", 0.44), ("r_knee", "r_ankle", 0.44),
            ("l_shoulder", "r_shoulder", 0.38)]
    est = np.stack([np.linalg.norm(kp[:, K[a], :2] - kp[:, K[b], :2], axis=1) / m
                    for a, b, m in segs], 1)
    # Foreshortening only ever shrinks a segment: take a high quantile per
    # frame, then a high rolling quantile over ~1 s (a max would let one
    # garbage pose spike the scale).
    per_frame = np.quantile(est, 0.85, axis=1)
    # A skier spans at least ~0.9 m in their longest image dimension, so the
    # scale can't exceed extent / 0.9 m.
    extent = np.maximum(np.ptp(kp[:, :, 0], axis=1), np.ptp(kp[:, :, 1], axis=1))
    per_frame = np.minimum(per_frame, extent / 0.9 + 1e-6)
    w = max(3, int(fps))
    return np.maximum(_rolling_quantile(per_frame, w, 0.8), 1.0)


def body_signals(kp: np.ndarray, fps: float, cam: np.ndarray | None = None) -> BodySignals:
    """`cam`: optional [T, 2, 3] maps from each frame into stabilised coords."""
    reliable = frame_reliable(kp)
    kp = fill_gaps(fix_lr_swaps(kp))
    T = len(kp)
    s = px_per_metre(kp, fps)
    P = lambda n: kp[:, K[n], :2]  # noqa: E731
    hip = (P("l_hip") + P("r_hip")) / 2
    if cam is not None and len(cam) == T:
        hip_stab = np.einsum("tij,tj->ti", cam[:, :, :2], hip) + cam[:, :, 2]
    else:
        hip_stab = hip.copy()
    neck = (P("l_shoulder") + P("r_shoulder")) / 2
    up = neck - hip
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
    up = smooth(up, 3)
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
    # Image y points down, so "screen-up" for an upright skier is (0, -1).
    perp = np.stack([-up[:, 1], up[:, 0]], 1)  # sideways relative to the torso

    def side(v, metres):
        return (v * perp).sum(1) / (s * metres)

    left = 0.5 * side(P("l_shoulder") - P("r_shoulder"), 0.38) \
        + 0.5 * side(P("l_hip") - P("r_hip"), 0.20)
    foot = 0.5 * (side(P("l_big_toe") - P("l_heel"), 0.28) + side(P("r_big_toe") - P("r_heel"), 0.28))
    knee = 0.5 * (side(P("l_knee") - P("l_hip"), 0.30) + side(P("r_knee") - P("r_hip"), 0.30))
    nose_conf = kp[:, K["nose"], 2]
    nose = side(P("nose") - (P("l_ear") + P("r_ear")) / 2, 0.10)
    fwd = 0.45 * foot + 0.35 * knee + 0.20 * np.where(nose_conf > 0.5, nose, foot)
    left, fwd = smooth(left, 3), smooth(fwd, 3)
    quality = np.clip(np.hypot(left, fwd) / 0.6, 0, 1) * reliable
    yaw = _accumulate_angle(np.arctan2(fwd, left), quality > 0.3)

    torso = _accumulate_angle(np.arctan2(up[:, 0], -up[:, 1]), reliable)
    inverted = (up[:, 1] > 0.25) & reliable

    hands = np.stack([P("l_wrist"), P("r_wrist")], 1)  # [T, 2, 2]
    feet = np.stack([
        np.stack([P("l_ankle"), P("l_big_toe"), P("l_heel")], 1),
        np.stack([P("r_ankle"), P("r_big_toe"), P("r_heel")], 1),
    ], 1)  # [T, 2 feet, 3 pts, 2]
    # Extend each foot along the ski so tip/tail grabs register.
    d = (feet[:, :, 1] - feet[:, :, 2])
    tip = feet[:, :, 1] + 1.2 * d
    tail = feet[:, :, 2] - 1.2 * d
    feet = np.concatenate([feet, tip[:, :, None], tail[:, :, None]], 2)
    dist = np.linalg.norm(hands[:, :, None, None, :] - feet[:, None, :, :, :], axis=-1)
    hand_foot = dist.min(-1) / s[:, None, None]
    hand_foot = np.where(reliable[:, None, None], hand_foot, 9.0)  # no grabs read from junk poses
    assert hand_foot.shape == (T, 2, 2)

    return BodySignals(s, hip, hip_stab, up, yaw, quality, torso, inverted, hand_foot, reliable)


FEATURE_DIM = NUM_KP * 3 + 13


def model_features(kp: np.ndarray, fps: float, cam: np.ndarray | None = None) -> np.ndarray:
    """[T, FEATURE_DIM] input for the temporal model."""
    sig = body_signals(kp, fps, cam)
    kp = fill_gaps(fix_lr_swaps(kp))
    rel = (kp[:, :, :2] - sig.hip[:, None, :]) / sig.px_per_m[:, None, None]
    conf = kp[:, :, 2:3]
    ppm = np.median(sig.px_per_m)
    vel = np.gradient(sig.hip_stab, axis=0) * fps / ppm          # m/s, stabilised
    acc_y = np.gradient(smooth(vel[:, 1], 5)) * fps / 9.81          # in g, +down
    extra = np.stack([
        np.sin(sig.yaw), np.cos(sig.yaw), np.gradient(sig.yaw) * fps / 10,
        np.sin(sig.torso), np.cos(sig.torso), np.gradient(sig.torso) * fps / 10,
        sig.hand_foot.min(axis=(1, 2)), vel[:, 0] / 10, vel[:, 1] / 10,
        np.clip(acc_y, -3, 3), sig.reliable.astype(np.float32), sig.yaw_quality,
        (sig.hip_stab[:, 1] - sig.hip_stab[:, 1].mean()) / ppm / 3,
    ], 1)
    out = np.concatenate([rel.reshape(len(kp), -1), conf.reshape(len(kp), -1), extra], 1)
    return np.nan_to_num(out.astype(np.float32))
