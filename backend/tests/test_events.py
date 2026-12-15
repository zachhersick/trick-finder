import cv2
import numpy as np
import pytest

from trickfinder.features.camera import CameraMotion, accumulate
from trickfinder.features.kinematics import fix_lr_swaps
from trickfinder.inference.events import EventAnalyzer
from trickfinder.inference.model_predictor import joint_decode, valid
from trickfinder.inference.events import segment_offline
from trickfinder.phases import air_evidence
from trickfinder.pose.keypoints import FLIP_PAIRS
from trickfinder.synth.skier import NEGATIVE_KINDS, generate, generate_negative
from trickfinder.taxonomy import HEADS, parse_call

I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def run(kps, steps, fps):
    an = EventAnalyzer(fps)
    ev = []
    for k, s in zip(kps, steps):
        ev += an.push(k, s)
    return ev + an.flush()


def padded(clip, pad_s=1.5):
    n = int(pad_s * clip.fps)
    kps = [clip.kp[0]] * n + list(clip.kp) + [clip.kp[-1]] * n
    steps = [I] * n + list(clip.steps) + [I] * n
    return kps, steps


def test_ballistic_evidence_high_in_air_low_on_negatives():
    for seed in range(5):
        c = generate(parse_call("seven"), seed=seed)
        ev = air_evidence(c.kp, c.fps, c.cam)
        mid = slice(c.air_start + 3, c.air_end - 3)
        assert ev.score[mid].mean() > 0.6
    for kind in ("ride", "carve", "stand", "butter"):
        n = generate_negative(kind, seed=7)
        assert not segment_offline(n.kp, n.fps, n.steps), kind


def test_camera_motion_recovers_a_pan():
    rng = np.random.default_rng(0)
    base = (rng.random((540, 960)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 3)
    base = cv2.cvtColor(cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    cm = CameraMotion()
    steps, cuts = [], []
    for t in range(8):
        m = np.float32([[1, 0, -6 * t], [0, 1, -2 * t]])
        frame = cv2.warpAffine(base, m, (800, 450))
        s, c = cm.step(frame)
        steps.append(s); cuts.append(c)
    acc = accumulate(np.array(steps), np.array(cuts))
    assert acc[-1][0, 2] == pytest.approx(42, abs=2)
    assert acc[-1][1, 2] == pytest.approx(14, abs=2)


def test_one_call_per_jump_even_with_a_midair_dropout():
    for seed in range(4):
        c = generate(parse_call("japan five"), seed=seed)
        kps, steps = padded(c)
        n = int(1.5 * c.fps)
        mid = n + (c.air_start + c.air_end) // 2
        for j in range(mid, mid + 2):  # pose lost for two frames mid-air
            kps[j] = None
        calls = [e for e in run(kps, steps, c.fps) if e["type"] == "call"]
        assert len(calls) == 1, seed


def test_no_calls_for_a_minute_of_riding():
    fps, an, events, frames = 30.0, EventAnalyzer(30.0), [], 0
    for i, kind in enumerate(["ride", "carve", "stand", "butter", "ride", "carve"] * 3):
        n = generate_negative(kind, seed=100 + i, fps=fps)
        events += an.cut()   # separate clips = separate shots, as in edited footage
        for k, s in zip(n.kp, n.steps):
            events += an.push(k, s)
        frames += len(n.kp)
    events += an.flush()
    assert frames / fps > 50
    assert not [e for e in events if e["type"] == "call"]


def test_joint_decoding_is_always_a_valid_trick():
    rng = np.random.default_rng(1)
    for _ in range(500):
        probs = {h: rng.dirichlet(np.ones(len(v)) * 0.3) for h, v in HEADS.items()}
        best, p = joint_decode(probs)
        assert valid(best["axis"], best["inversions"], best["spin"])
        assert 0 < p <= 1


def test_lr_fix_repairs_isolated_swaps_and_leaves_clean_clips_alone():
    c = generate_negative("ride", seed=3, noise=0.3, lr_swap_prob=0)
    assert np.allclose(fix_lr_swaps(c.kp), c.kp)
    kp = c.kp.copy()
    for t in (20, 45):
        for a, b in FLIP_PAIRS:
            kp[t, [a, b]] = kp[t, [b, a]]
    fixed = fix_lr_swaps(kp)
    assert np.allclose(fixed[[20, 45], :, :2], c.kp[[20, 45], :, :2])


@pytest.mark.parametrize("kind", NEGATIVE_KINDS)
def test_negatives_generate(kind):
    n = generate_negative(kind, seed=1)
    assert n.kp.shape[1:] == (26, 3) and not n.is_jump and n.cam.shape == (len(n.kp), 2, 3)
