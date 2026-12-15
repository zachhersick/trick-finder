"""The no-training fallback predictor and offline jump segmentation."""
import pytest

from trickfinder.inference.events import segment_offline
from trickfinder.inference.heuristics import HeuristicPredictor
from trickfinder.synth.skier import generate
from trickfinder.taxonomy import parse_call


@pytest.mark.parametrize("call,spin", [("three", 360), ("seven", 720), ("ten", 1080)])
def test_heuristic_counts_flat_spins(call, spin):
    hits = 0
    for seed in range(5):
        clip = generate(parse_call(call), seed=seed)
        pred = HeuristicPredictor().predict(clip.kp, clip.fps, (clip.air_start, clip.air_end), cam=clip.cam)
        hits += pred.components.spin == spin
    assert hits >= 4


def test_heuristic_sees_backflip_inversion():
    clip = generate(parse_call("backflip"), seed=3)
    pred = HeuristicPredictor().predict(clip.kp, clip.fps, (clip.air_start, clip.air_end), cam=clip.cam)
    assert pred.components.inversions == 1
    assert pred.components.axis in ("backflip", "frontflip")


def test_offline_segmentation_finds_the_jump():
    good = 0
    for seed in range(10):
        clip = generate(parse_call("japan five"), seed=seed)
        wins = segment_offline(clip.kp, clip.fps, clip.steps)
        if len(wins) == 1:
            a, b = wins[0]
            inter = max(0, min(b, clip.air_end) - max(a, clip.air_start))
            union = max(b, clip.air_end) - min(a, clip.air_start)
            good += inter / union > 0.5
    assert good >= 8
