"""Trained temporal model, run with onnxruntime (no torch needed to serve).

Decoding is joint, not per-head: every *valid* combination of
(takeoff, axis, inversions, spin, landing) is scored by the sum of its head
log-probabilities and the best one wins, so the call is always one coherent
trick (no "flat with 2 inversions", no "backflip 1080"). Grab and direction
don't interact with the rest and take their own argmax.
"""

from __future__ import annotations

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..features.kinematics import FEATURE_DIM, body_signals
from ..models.window import SEQ_LEN, make_window
from ..taxonomy import AXES, FLIPS, HEADS, INVERSIONS, LANDINGS, OFF_AXIS, SPINS, TAKEOFFS, TrickComponents
from .heuristics import expand_window, jump_probability, measure_spin
from .types import Prediction

MODEL_VERSION = 2
LANDING_MISMATCH_LOGP = np.log(0.15)   # allowed (flagged), but needs strong evidence
# Below this confidence the call is "Jump, trick unclear". Calibrated on 400
# fresh synthetic tricks: calls at or above 0.7 were right 81% of the time,
# calls below it only ~33%. Re-calibrate after retraining (AGENTS.md).
UNSURE_BELOW = 0.7


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def valid(axis: str, inv: int, spin: int) -> bool:
    if axis == "flat":
        return inv == 0
    if axis in FLIPS:
        return inv >= 1 and spin <= 360
    if axis in OFF_AXIS:
        return inv >= 1 and spin >= 360
    return False


@lru_cache(maxsize=1)
def combo_table() -> tuple[np.ndarray, np.ndarray]:
    """Index table of all valid (takeoff, axis, inversions, spin, landing) combos
    and the log-penalty for landing-parity mismatch."""
    rows, pen = [], []
    for ti, ai, ii, si, li in itertools.product(range(len(TAKEOFFS)), range(len(AXES)),
                                               range(len(INVERSIONS)), range(len(SPINS)),
                                               range(len(LANDINGS))):
        if not valid(AXES[ai], INVERSIONS[ii], SPINS[si]):
            continue
        c = TrickComponents(takeoff=TAKEOFFS[ti], spin=SPINS[si])
        rows.append((ti, ai, ii, si, li))
        pen.append(0.0 if LANDINGS[li] == c.expected_landing() else LANDING_MISMATCH_LOGP)
    return np.array(rows), np.array(pen)


def joint_decode(probs: dict[str, np.ndarray]) -> tuple[dict, float]:
    """Best valid combination and its probability (normalised over valid combos)."""
    rows, pen = combo_table()
    lp = {h: np.log(np.maximum(probs[h], 1e-9)) for h in ("takeoff", "axis", "inversions", "spin", "landing")}
    score = (lp["takeoff"][rows[:, 0]] + lp["axis"][rows[:, 1]] + lp["inversions"][rows[:, 2]]
             + lp["spin"][rows[:, 3]] + lp["landing"][rows[:, 4]] + pen)
    best = int(np.argmax(score))
    p = np.exp(score - score.max()); p /= p.sum()
    t, a, i, s, l = rows[best]
    return {"takeoff": TAKEOFFS[t], "axis": AXES[a], "inversions": INVERSIONS[i],
            "spin": SPINS[s], "landing": LANDINGS[l]}, float(p[best])


class OnnxPredictor:
    name = "model"

    def __init__(self, path: Path):
        import onnxruntime as ort

        meta_path = Path(path).with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if (self.meta.get("version") != MODEL_VERSION or self.meta.get("feature_dim") != FEATURE_DIM
                or self.meta.get("seq_len") != SEQ_LEN
                or self.meta.get("heads") != {h: list(v) for h, v in HEADS.items()}):
            raise ValueError("model was trained for a different version, taxonomy or feature set; retrain")
        # Calibrated "trick unclear" threshold from training (models/train.calibrate).
        self.unsure_below = float(self.meta.get("unsure_below") or UNSURE_BELOW)
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(path), providers=providers)
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def predict(self, kp: np.ndarray, fps: float, air: tuple[int, int], partial: bool = False,
                cam: np.ndarray | None = None) -> Prediction:
        sig = body_signals(kp, fps, cam)
        a, b = expand_window(sig, *air, fps)
        a, b = max(a, air[0] - int(0.3 * fps)), min(b, air[1] + int(0.3 * fps))
        x = make_window(kp, fps, (a, b), cam)[None]
        raw = dict(zip(self.outputs, self.sess.run(None, {"features": x})))
        P = {h: _softmax(raw[h][0]) for h in raw}
        best, p_combo = joint_decode(P)
        grab = HEADS["grab"][int(P["grab"].argmax())]
        direction = HEADS["direction"][int(P["direction"].argmax())]
        c = TrickComponents(**best, grab=grab, direction=direction).normalized()
        probs = {h: {str(v): float(pi) for v, pi in zip(HEADS[h], P[h])} for h in HEADS}
        # Gate: the model's own is_jump, tempered by the physics evidence so a
        # model trained mostly on synthetic data can't call a jump the hip
        # trajectory clearly says never happened.
        p_model = float(P["is_jump"][1]) if "is_jump" in P else 1.0
        p_phys = jump_probability(kp, fps, air, cam, sig)
        jump_p = float(np.sqrt(p_model * p_phys))
        conf = float(np.sqrt(p_combo * P["grab"].max()))
        return Prediction(components=c, probs=probs, confidence=conf * jump_p ** 0.5,
                          spin_live=measure_spin(sig, a, b), predictor=self.name,
                          jump_prob=jump_p, unsure_below=self.unsure_below,
                          extra={"p_model_jump": p_model, "p_phys_jump": p_phys})
