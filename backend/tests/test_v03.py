"""v0.3: multi-person tracking, one-trick clips, spoken-call linking, analysis output."""
import json
import os
import tempfile

os.environ.setdefault("TRICKFINDER_DATA", tempfile.mkdtemp(prefix="tf-test-"))
os.environ.setdefault("TRICKFINDER_MODELS", tempfile.mkdtemp(prefix="tf-models-"))  # heuristic only

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from trickfinder.inference.frames import APP_DIM, CACHE_VERSION, FrameObs, cache_path  # noqa: E402
from trickfinder.inference.scene import SceneRunner  # noqa: E402
from trickfinder.store import Store  # noqa: E402
from trickfinder.synth.skier import generate, generate_negative  # noqa: E402
from trickfinder.taxonomy import TrickComponents, compose_name, find_calls, parse_call  # noqa: E402

I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def _box(kp):
    return np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()], np.float32)


def synthetic_video(store: Store, vid: str, segments) -> dict:
    """Write a v2 cache for a fake video made of synthetic clips (a new shot each)."""
    B, P, M, C, T, A = [], [], [], [], [], []
    fps, t, jumps = 30.0, 0.0, []
    app = np.zeros(APP_DIM, np.float16); app[7] = 1
    for clip in segments:
        if clip.is_jump:
            jumps.append((t + clip.air_start / fps, t + clip.air_end / fps, compose_name(clip.components)))
        for i in range(len(clip.kp)):
            b = np.full((4, 4), np.nan, np.float32); b[0] = _box(clip.kp[i])
            p = np.zeros((4, 26, 3), np.float32); p[0] = clip.kp[i]
            a = np.zeros((4, APP_DIM), np.float16); a[0] = app
            B.append(b); P.append(p); M.append(clip.steps[i]); C.append(i == 0); T.append(t); A.append(a)
            t += 1 / fps
    out = cache_path(store.dir, vid)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, boxes=np.stack(B), poses=np.stack(P), cam=np.stack(M), cut=np.array(C),
                        t=np.array(T), app=np.stack(A), fps=fps, width=1280, height=720, stride=1,
                        version=CACHE_VERSION)
    store.add_video(str(store.dir / "videos" / f"{vid}.mp4"), title=vid, fps=fps, duration=t, id=vid)
    return {"jumps": jumps, "duration": t}


@pytest.fixture(scope="module")
def two_jump_video():
    store = Store()
    segs = [generate_negative("ride", seed=1, fps=30), generate(parse_call("seven"), seed=4, fps=30),
            generate_negative("stand", seed=2, fps=30), generate(parse_call("japan three"), seed=8, fps=30),
            generate_negative("ride", seed=3, fps=30)]
    return store, "synthvid", synthetic_video(store, "synthvid", segs)


def test_tracker_keeps_identities_and_calls_only_the_jumper():
    J = generate(parse_call("seven"), seed=4, fps=30, noise=0.4)
    R = generate_negative("ride", seed=5, fps=30, noise=0.4)
    T = min(len(J.kp), len(R.kp))

    def place(kp, x0):
        kp = kp.copy(); c = kp[:, :, :2].reshape(-1, 2).mean(0); kp[:, :, :2] += np.array([x0, 360]) - c
        return kp
    a, b = place(J.kp[:T], 500), place(R.kp[:T], 800)
    b[:, :, 0] -= np.linspace(0, 500, T)[:, None]          # the rider crosses the jumper
    appA = np.zeros(APP_DIM, np.float32); appA[5] = 1
    appB = np.zeros(APP_DIM, np.float32); appB[40] = 1
    r = SceneRunner(30, 1280, 720)
    events = []
    for i in range(T):
        boxes = np.stack([_box(a[i]), _box(b[i])]); poses = np.stack([a[i], b[i]]); app = np.stack([appA, appB])
        if i % 2:                                            # detection order shuffles every frame
            boxes, poses, app = boxes[::-1], poses[::-1], app[::-1]
        events += r.push(FrameObs(boxes, poses, J.steps[i], False, app))[0]
    events += r.flush()
    calls = [e for e in events if e["type"] == "call"]
    assert len(calls) == 1 and calls[0]["components"]["spin"] == 720
    assert len(r.tracker.tracks) == 2                        # no identity churn


def test_analysis_output_schema(two_jump_video):
    from trickfinder.analysis.jobs import analyse
    store, vid, truth = two_jump_video
    r = analyse(vid, store)
    assert {"video_id", "fps", "width", "height", "frames", "events", "rejected"} <= set(r)
    n = len(r["frames"]["t"])
    assert all(len(r["frames"][k]) == n for k in ("athlete", "box", "pose", "tracks"))
    assert len(r["events"]) == 2
    for e in r["events"]:
        assert e["t0"] < e["t1"] <= e["lock_t"]
        assert {"name", "guess", "certain", "track_id", "components"} <= set(e)


def test_split_gives_exactly_one_jump_per_clip(two_jump_video):
    from trickfinder.labeling.split import count_jumps, split_video
    store, vid, truth = two_jump_video
    rep = split_video(store, vid, cut_files=False)
    assert len(rep.kept) == 2, rep.dropped
    for k in rep.kept:
        assert len(count_jumps(store, vid, k["t0"], k["t1"])) == 1
    # Clips never overlap each other.
    (a0, a1), (b0, b1) = sorted((k["t0"], k["t1"]) for k in rep.kept)
    assert a1 <= b0


def test_find_calls_inside_sentences():
    def words(s):
        return [{"w": w, "start": i * 0.35, "end": i * 0.35 + 0.3} for i, w in enumerate(s.split())]
    got = lambda s: [compose_name(TrickComponents.from_dict(c["components"])) for c in find_calls(words(s))]  # noqa: E731
    assert got("okay I'm gonna try a switch dub nine japan right here") == ["Switch Double Cork 9 Japan"]
    assert got("usually the top 12 men and eight women make finals") == []
    assert got("I'll do a left double cork ten eighty") == ["Double Cork 1080"]
    assert got("cork seven with a mute grab") == ["Cork 7 Mute"]


def test_spoken_calls_link_to_the_next_jump(two_jump_video):
    from trickfinder.labeling.autolabel import link_calls
    store, vid, truth = two_jump_video
    (j1a, j1b, _), (j2a, j2b, _) = truth["jumps"]
    words = []

    def say(text, t):
        for i, w in enumerate(text.split()):
            words.append({"w": w, "start": t + 0.3 * i, "end": t + 0.3 * i + 0.25})
    say("alright gonna do a seven", j1a - 3.0)       # call -> jump 1
    say("sick switch seven", j1b + 0.8)              # commentary after landing: ignored
    say("now a japan three", j2a - 2.5)              # call -> jump 2
    say("and a switch nine", truth["duration"] - 0.5)  # no jump after it
    tp = store.dir / "transcripts" / f"{vid}.json"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(json.dumps({"source": "test", "cues": [], "words": words}))
    rep = link_calls(store.video(vid), store, dry_run=True)
    assert [x["trick"] for x in rep["linked"]] == ["720", "Japan 3"]
    reasons = {x["call"]: x["reason"] for x in rep["dropped"]}
    assert reasons["switch seven"].startswith("commentary")
    assert "no jump" in reasons["switch nine"]


def test_calibration_picks_a_threshold():
    torch = pytest.importorskip("torch")
    from trickfinder.models.dataset import synthetic_set
    from trickfinder.models.temporal import TrickTransformer
    from trickfinder.models.train import calibrate
    X, Y = synthetic_set(40, seed0=5, neg_frac=0.0)
    out = calibrate(TrickTransformer(), X, Y, "cpu")
    assert out["n"] == 40 and 0.3 <= out["unsure_below"] <= 0.95
    _ = torch
