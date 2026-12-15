"""Airborne detection: is the skier actually off a jump?

Primary cue is physics. In the air the body follows a parabola under gravity,
so after removing camera motion the hip height fits y(t) = c + v*t + g/2*t^2
with g = 9.81 m/s^2 converted to pixels by the skier's own body scale.
Riding, standing, carving and rail slides don't: their path is flat, linear or
follows the terrain.

Secondary cue for when stabilisation is weak (whip pans, featureless snow):
a clear inversion (flip or cork) or a large, cleanly-read rotation. Plain
rotation on the snow (butters, turning around) stays below that bar.

The live analyzer (inference/events.py) uses these; offline segmentation
(events.segment_offline) runs the live analyzer itself, so both behave identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features.kinematics import body_signals

G = 9.81


@dataclass
class AirParams:
    win_s: float = 0.4           # parabola fit window
    min_air_s: float = 0.35      # shortest flight we call (pops onto rails are shorter)
    merge_gap_s: float = 0.4     # evidence gaps shorter than this stay one event
    max_air_s: float = 10.0      # slow-motion edits can stretch a jump a lot
    rot_window_s: float = 1.2
    rot_trigger_deg: float = 450.0
    invert_s: float = 0.15
    score_on: float = 0.5


def _ramp(x, x0, x1):
    return np.clip((x - x0) / (x1 - x0), 0, 1)


def ballistic_score(y: np.ndarray, ppm: np.ndarray, fps: float, p: AirParams | None = None):
    """Per-frame score in [0,1] that the hip is in free flight around that frame.

    y: stabilised hip y in pixels (+down). ppm: body scale (px per metre).
    Returns (score, accel_ratio) where accel_ratio = fitted accel / g.
    """
    p = p or AirParams()
    T = len(y)
    n = max(7, int(round(p.win_s * fps)) | 1)
    score = np.zeros(T); ratio = np.zeros(T)
    if T < n:
        return score, ratio
    h = n // 2
    tt = (np.arange(n) - h) / fps
    X = np.stack([np.ones(n), tt, tt * tt], 1)
    pinv = np.linalg.pinv(X)                                   # [3, n]
    W = np.lib.stride_tricks.sliding_window_view(y, n)         # [T-n+1, n]
    coef = W @ pinv.T                                          # [., 3]
    resid = W - coef @ X.T
    rms = np.sqrt((resid ** 2).mean(1))
    scale = np.lib.stride_tricks.sliding_window_view(ppm, n).mean(1)
    r = 2 * coef[:, 2] / (G * scale)
    rms_m = rms / scale
    # Real time: r ~ 1. Slow motion shrinks r (half speed -> 1/4), so allow a
    # weaker, partial score down to ~0.12 rather than missing edits entirely.
    f_r = np.where(r < 0.5, 0.6 * _ramp(r, 0.12, 0.35) + 0.4 * _ramp(r, 0.35, 0.5),
                   1 - _ramp(r, 1.8, 2.6))
    f_fit = 1 - _ramp(rms_m, 0.04, 0.12)
    score[h:T - h] = f_r * f_fit
    ratio[h:T - h] = r
    return score, ratio


def rotation_trigger(sig, fps: float, p: AirParams | None = None) -> np.ndarray:
    """[T] bool: an unmistakable aerial rotation (inversion, or a big clean spin)."""
    p = p or AirParams()
    T = len(sig.yaw)
    out = np.zeros(T, bool)
    inv = sig.inverted.astype(int)
    k = max(2, int(p.invert_s * fps))
    if T >= k:
        run = np.convolve(inv, np.ones(k, int), mode="same")
        out |= run >= k
    w = max(3, int(p.rot_window_s * fps))
    if T > w:
        turn = np.degrees(np.abs(sig.yaw[w:] - sig.yaw[:-w]))
        big = np.zeros(T, bool)
        big[w // 2: w // 2 + len(turn)] = turn >= p.rot_trigger_deg
        out |= big
    return out


@dataclass
class AirEvidence:
    score: np.ndarray       # [T] ballistic score
    ratio: np.ndarray       # [T] accel / g
    rot: np.ndarray         # [T] rotation trigger
    airborne: np.ndarray    # [T] bool, combined


def air_evidence(kp: np.ndarray, fps: float, cam: np.ndarray | None = None,
                 p: AirParams | None = None, sig=None) -> AirEvidence:
    p = p or AirParams()
    sig = sig or body_signals(kp, fps, cam)
    score, ratio = ballistic_score(sig.hip_stab[:, 1], sig.px_per_m, fps, p)
    rot = rotation_trigger(sig, fps, p)
    seen = kp[:, :, 2].mean(1) > 0.05
    # Flight is only judged on readable skeletons: tiny or garbage poses in
    # the background produce hip jitter that can look ballistic.
    k = min(max(3, int(0.3 * fps)), len(kp))
    readable = np.convolve(sig.reliable.astype(float), np.ones(k) / k, mode="same")[:len(kp)] > 0.6
    airborne = ((score >= p.score_on) | rot) & seen & readable
    return AirEvidence(score, ratio, rot, airborne)


def segments(airborne: np.ndarray, fps: float, p: AirParams | None = None) -> list[tuple[int, int]]:
    """Merge evidence into jump windows [start, end)."""
    p = p or AirParams()
    gap = int(p.merge_gap_s * fps)
    out: list[list[int]] = []
    idx = np.where(airborne)[0]
    for i in idx:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    h = max(7, int(round(p.win_s * fps)) | 1) // 2
    res = []
    for a, b in out:
        # Length is judged on the frames that actually scored; then the window
        # grows ~half a fit window each side, since flight extends past them.
        if not (p.min_air_s * fps <= b - a <= p.max_air_s * fps):
            continue
        res.append((max(0, a - h // 2), min(len(airborne), b + h // 2)))
    return res
