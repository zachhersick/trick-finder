"""Rule-based trick reader. Works with zero training data.

It is the day-one predictor and the fallback whenever no trained model is
present. Expect it to be decent on flat spins and grabs filmed side-on and
rough on corks; the temporal model is the long-term path.
"""

from __future__ import annotations

import numpy as np

from ..features.kinematics import BodySignals, body_signals
from ..pose.keypoints import K
from ..taxonomy import HEADS, SPINS, TrickComponents
from .types import Prediction

# The heuristic's confidence barely tracks correctness (synthetic: 39% right
# even above 0.7), so it names a trick only when very sure.
UNSURE_BELOW = 0.75
GRAB_DIST_M = 0.15       # wrist within this of a foot/ski point = touching
GRAB_MIN_S = 0.2        # must hold at least this long


def _soft(head: str, value, p: float) -> dict:
    vals = HEADS[head]
    rest = (1 - p) / max(len(vals) - 1, 1)
    return {str(v): (p if v == value else rest) for v in vals}


def spin_distribution(deg: float) -> dict:
    sigma = 55 + 0.06 * deg
    w = np.exp(-0.5 * ((np.array(SPINS) - deg) / sigma) ** 2) + 1e-4
    w /= w.sum()
    return {str(s): float(p) for s, p in zip(SPINS, w)}


def measure_spin(sig: BodySignals, a: int, b: int) -> float:
    """Degrees of heading change across frames a..b (absolute).

    Exact enough for flat spins. While inverted the heading is unreadable, so
    corks come out short; `predict` adds 360 per inversion to compensate.
    """
    if b - a < 2:
        return 0.0
    k = max(1, min(3, (b - a) // 8))
    start, end = sig.yaw[a:a + k].mean(), sig.yaw[b - k:b].mean()
    return float(abs(np.degrees(end - start)))


def count_inversions(sig: BodySignals, a: int, b: int) -> int:
    torso_turns = abs(np.degrees(sig.torso[b - 1] - sig.torso[a])) / 360 if b - a > 1 else 0
    inv = sig.inverted[a:b].astype(int)
    episodes = int(((np.diff(inv) == 1).sum()) + (inv[0] if len(inv) else 0))
    return int(min(3, max(round(torso_turns), episodes)))


def detect_grab(kp: np.ndarray, sig: BodySignals, a: int, b: int, fps: float):
    """Returns (grab name, probability, (start, end) frames or None)."""
    hf = sig.hand_foot[a:b]  # [t, hand, foot]
    touching = hf < GRAB_DIST_M
    any_touch = touching.any(axis=(1, 2))
    if any_touch.sum() < GRAB_MIN_S * fps:
        return "none", 0.75, None
    frames = np.where(any_touch)[0] + a
    t = touching[frames - a]

    # Truck driver: each hand on a different ski at the same time.
    both = ((t[:, 0, 0] & t[:, 1, 1]) | (t[:, 0, 1] & t[:, 1, 0])).mean() > 0.6
    if both:
        return "truck_driver", 0.55, (int(frames[0]), int(frames[-1]))

    votes: dict[str, float] = {}
    for i in frames:
        h, f = np.unravel_index(np.argmin(sig.hand_foot[i]), (2, 2))
        hand = ("l", "r")[h]; foot = ("l", "r")[f]
        w = kp[i, K[f"{hand}_wrist"], :2]
        ankle = kp[i, K[f"{foot}_ankle"], :2]
        d = kp[i, K[f"{foot}_big_toe"], :2] - kp[i, K[f"{foot}_heel"], :2]
        along = float(np.dot(w - ankle, d) / max(np.dot(d, d), 1e-6))
        cross = hand != foot
        if along > 1.8:
            g = "nose"
        elif along > 0.35:
            other = "r" if foot == "l" else "l"
            hip = sig.hip[i]
            tucked = np.linalg.norm(kp[i, K[f"{foot}_ankle"], :2] - hip) < \
                0.8 * np.linalg.norm(kp[i, K[f"{other}_ankle"], :2] - hip)
            g = "japan" if (cross and tucked) else "mute"
        elif along > -0.4:
            g = "octo" if cross else "safety"
        elif along > -1.3:
            g = "critical" if cross else "tail"
        else:
            g = "blunt"
        votes[g] = votes.get(g, 0) + 1
    g = max(votes, key=votes.get)
    p = 0.35 + 0.4 * votes[g] / sum(votes.values())
    return g, p, (int(frames[0]), int(frames[-1]))


def facing_vs_travel(sig: BodySignals, a: int, b: int, fps: float) -> tuple[str, float]:
    """Is the skier facing the way they travel over frames a..b?"""
    if b - a < 3:
        return "forward", 0.55
    vx = (sig.hip[b - 1] - sig.hip[a]) @ np.array([1.0, 0.0]) / ((b - a) / fps) / np.median(sig.px_per_m[a:b])
    # Facing direction along image x: torso-perpendicular "forward" signal.
    fwd = np.median(np.sin(sig.yaw[a:b]) * sig.yaw_quality[a:b])
    if abs(vx) < 1.0 or abs(fwd) < 0.2:  # camera panning or skier head-on
        return "forward", 0.55
    same = np.sign(vx) == np.sign(fwd)
    return ("forward" if same else "switch"), 0.7


def expand_window(sig: BodySignals, a: int, b: int, fps: float, rate_deg_s: float = 40.0):
    """Air detection triggers once rotation is fast; the slow start and end of
    the rotation sit just outside. Grow the window while the body still turns."""
    rate = np.degrees(np.abs(np.gradient(sig.yaw)) + np.abs(np.gradient(sig.torso))) * fps
    k = 3
    rate = np.convolve(np.pad(rate, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    while a > 0 and rate[a - 1] > rate_deg_s:
        a -= 1
    while b < len(rate) and rate[b] > rate_deg_s:
        b += 1
    return a, b


def jump_probability(kp: np.ndarray, fps: float, air: tuple[int, int],
                     cam: np.ndarray | None = None, sig: BodySignals | None = None) -> float:
    """How sure are we this window is real flight (not riding, a rail, a roller)?
    Mean ballistic score over the window, boosted by clear aerial rotation."""
    from ..phases import air_evidence

    a, b = air
    if b - a < 2:
        return 0.0
    ev = air_evidence(kp, fps, cam, sig=sig)
    inner = ev.score[a:b]
    q = float(np.mean(np.sort(inner)[len(inner) // 3:])) if len(inner) else 0.0  # ignore edge frames
    p = 0.1 + 0.85 * q
    if ev.rot[a:b].any():
        p = max(p, 0.75)
    if (b - a) / fps < 0.35:
        p *= 0.5
    return float(np.clip(p, 0, 1))


class HeuristicPredictor:
    name = "heuristic"

    def predict(self, kp: np.ndarray, fps: float, air: tuple[int, int],
                partial: bool = False, cam: np.ndarray | None = None) -> Prediction:
        sig = body_signals(kp, fps, cam)
        a, b = expand_window(sig, *air, fps)
        # Bound the growth: rotation that started long before takeoff is riding.
        a, b = max(a, air[0] - int(0.3 * fps)), min(b, air[1] + int(0.3 * fps))
        spin_deg = measure_spin(sig, a, b)
        inv = count_inversions(sig, a, b)
        if inv and spin_deg > 150:
            spin_deg += 360 * inv
        grab, grab_p, grab_span = detect_grab(kp, sig, a, b, fps)
        takeoff, take_p = facing_vs_travel(sig, max(0, a - int(0.5 * fps)), a, fps)

        if inv == 0:
            axis, axis_p = "flat", 0.75
        elif spin_deg < 270:
            axis, axis_p = "backflip", 0.5
        else:
            axis, axis_p = "cork", 0.45

        spin_probs = spin_distribution(spin_deg)
        spin = int(max(spin_probs, key=spin_probs.get)) if not partial else int(round(spin_deg / 180) * 180)
        if axis in ("backflip", "frontflip") and spin < 360:
            spin = 0
            spin_probs = spin_distribution(0)
        comps = TrickComponents(takeoff=takeoff, axis=axis, inversions=inv, spin=spin,
                                grab=grab).normalized()
        probs = {
            "takeoff": _soft("takeoff", takeoff, take_p),
            "axis": _soft("axis", axis, axis_p),
            "inversions": _soft("inversions", comps.inversions, 0.6),
            "spin": spin_probs,
            "direction": _soft("direction", "unknown", 0.9),
            "grab": _soft("grab", grab, grab_p),
            "landing": _soft("landing", comps.landing, 0.6),
        }
        conf = float(np.exp(np.mean(np.log([
            probs["spin"][str(spin)], axis_p, grab_p, take_p]))))
        return Prediction(components=comps, probs=probs, confidence=conf,
                          spin_live=spin_deg, grab_span=grab_span, predictor=self.name,
                          jump_prob=jump_probability(kp, fps, air, cam, sig), unsure_below=UNSURE_BELOW)
