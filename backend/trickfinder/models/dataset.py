"""Training arrays: synthetic jumps and negatives, plus labelled real footage.

Targets per window: one class index per taxonomy head, then `is_jump`.
Negatives (no jump) supervise only `is_jump`; their trick heads are ignored.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..features.camera import IDENTITY, accumulate
from ..synth.skier import generate, generate_negative
from ..taxonomy import HEADS, TrickComponents
from .window import make_window, mirror

IGNORE = -1
N_TARGETS = len(HEADS) + 1   # + is_jump


def targets(c: TrickComponents | None, direction_known: bool = True) -> np.ndarray:
    if c is None:  # negative: not a jump
        out = np.full(N_TARGETS, IGNORE, np.int64)
        out[-1] = 0
        return out
    c = c.normalized()
    d = c.to_dict()
    out = []
    for h, vals in HEADS.items():
        if h == "direction" and (not direction_known or d[h] == "unknown") and c.spin:
            out.append(IGNORE)
        else:
            out.append(vals.index(d[h]))
    out.append(1)
    return np.array(out, dtype=np.int64)


def _jitter(rng, a, b, n, fps):
    """Simulate air-detector error so the model copes with loose windows."""
    j = lambda: int(rng.integers(-int(0.15 * fps), int(0.15 * fps) + 1))  # noqa: E731
    a = int(np.clip(a + j(), 0, max(0, b - 3)))
    b = int(np.clip(b + j(), a + 3, n))
    return a, b


def _synth_one(args):
    seed, neg_frac = args
    rng = np.random.default_rng(seed)
    noise = float(rng.uniform(0.5, 1.8))
    if rng.random() < neg_frac:
        clip = generate_negative(seed=seed, noise=noise)
    else:
        clip = generate(seed=seed, noise=noise)
    a, b = _jitter(rng, clip.air_start, clip.air_end, len(clip.kp), clip.fps)
    cam = clip.cam if rng.random() < 0.85 else None  # sometimes no stabilisation, like a failed estimate
    return make_window(clip.kp, clip.fps, (a, b), cam), targets(clip.components)


def synthetic_set(n: int, seed0: int = 0, workers: int = 0, neg_frac: float = 0.35):
    args = [(s, neg_frac) for s in range(seed0, seed0 + n)]
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_synth_one, args, chunksize=64)
    else:
        rows = [_synth_one(a) for a in args]
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])


def mirror_cam(cam: np.ndarray, width: float) -> np.ndarray:
    """Stabilisation maps for a horizontally mirrored video."""
    m = cam.copy()
    a, b, tx = cam[:, 0, 0], cam[:, 0, 1], cam[:, 0, 2]
    c, d, ty = cam[:, 1, 0], cam[:, 1, 1], cam[:, 1, 2]
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = a, -b, width - a * width - tx
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = -c, d, c * width + ty
    return m


def _track_from_cache(video_id: str, t0: float, t1: float, data_dir: Path):
    """The athlete's keypoints + per-frame camera steps for [t0, t1] of a cached video."""
    from ..inference.frames import cache_path, load_cache
    from ..inference.scene import athlete_sequence

    path = cache_path(data_dir, video_id)
    if not path.exists():
        return None
    fps, w, h, t, obs = load_cache(path)
    i0, i1 = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t1))
    seq = athlete_sequence(obs, fps, w, h, i0, i1)
    if seq is None or len(seq[0]) < 5:
        return None
    kp, steps, _ = seq
    return kp, steps, fps, w


def real_set(data_dir: Path, store=None, mirror_aug: bool = True, negatives_per_video: int = 40,
             seed: int = 0, include_eval_videos: bool = False):
    """Confirmed clips (positives) and random non-jump windows (negatives) from
    cached videos (`trickfinder cache-video`).

    Negatives are sampled only from videos that are NOT in data/eval/events.json
    (unless `include_eval_videos`), so `eval-video` stays a held-out test.
    Negatives also need the video's jumps to be known, so only videos with
    labelled clips or an explicit `"all_jumps_labelled": true` entry count."""
    from ..inference.events import segment_offline
    from ..store import Store

    store = store or Store(data_dir)
    rng = np.random.default_rng(seed)
    X, Y, G = [], [], []      # G: group id per window (video:clip) for leak-free validation splits
    group = [""]

    def add(kp, cam, fps, w, air, comps):
        X.append(make_window(kp, fps, air, cam)); Y.append(targets(comps)); G.append(group[0])
        if mirror_aug:
            m = None
            if comps is not None:
                d = comps.to_dict()
                d["direction"] = {"left": "right", "right": "left"}.get(d["direction"], d["direction"])
                m = TrickComponents.from_dict(d)
            X.append(make_window(mirror(kp, w), fps, air, mirror_cam(cam, w))); Y.append(targets(m))
            G.append(group[0])

    clips = store.clips("confirmed")
    busy: dict[str, list[tuple[float, float]]] = {}
    for clip in store.clips():
        busy.setdefault(clip["video_id"], []).append((clip["start"] - 1, clip["end"] + 1))
    # Every jump the detector found is off-limits for negatives too.
    from ..analysis.jobs import load_result
    for v in store.videos():
        r = load_result(store, v["id"])
        if r:
            busy.setdefault(v["id"], []).extend((e["t0"] - 1.5, e["t1"] + 1.5) for e in r["events"])
    gt_path = Path(data_dir) / "eval" / "events.json"
    eval_videos: set[str] = set()
    if gt_path.exists():
        for vid, g in json.loads(gt_path.read_text())["videos"].items():
            eval_videos.add(vid)
            busy.setdefault(vid, []).extend((j["t0"] - 1.5, j["t1"] + 1.5) for j in g.get("jumps", []))
            busy[vid].extend((a, b) for a, b in g.get("ignore", []))

    for clip in clips:
        if not clip.get("components"):
            continue
        tr = _track_from_cache(clip["video_id"], clip["start"], clip["end"], Path(data_dir))
        if tr is None:
            continue
        kp, steps, fps, w = tr
        group[0] = f"{clip['video_id']}:{clip['id']}"
        wins = segment_offline(kp, fps, steps)
        air = max(wins, key=lambda x: x[1] - x[0]) if wins else (int(0.15 * len(kp)), int(0.85 * len(kp)))
        add(kp, accumulate(steps), fps, w, air, TrickComponents.from_dict(clip["components"]))

    n_pos = len(X)
    for v in store.videos():
        dur = v.get("duration") or 0
        if dur < 5 or (v["id"] in eval_videos and not include_eval_videos):
            continue
        if v["id"] not in busy and not v.get("all_jumps_labelled"):
            continue  # unlabelled video: random windows might contain jumps
        taken = 0
        for _ in range(negatives_per_video * 4):
            if taken >= negatives_per_video:
                break
            L = rng.uniform(1.5, 3.5)
            t0 = rng.uniform(0, max(0.1, dur - L))
            if any(t0 < b and t0 + L > a for a, b in busy.get(v["id"], [])):
                continue
            tr = _track_from_cache(v["id"], t0, t0 + L, Path(data_dir))
            if tr is None:
                break
            kp, steps, fps, w = tr
            group[0] = f"{v['id']}:neg{taken}"
            cam = accumulate(steps)
            if (kp[:, :, 2].mean(1) > 0.2).mean() < 0.6:
                continue  # mostly no skier in view: nothing to learn
            n = len(kp)
            a = int(rng.integers(0, max(1, n // 3))); b = min(n, a + int(rng.uniform(0.5, 2.0) * fps))
            add(kp, cam, fps, w, (a, b), None)
            taken += 1
    print(f"real: {n_pos} positive windows, {len(X) - n_pos} negative windows (with mirroring)")
    if not X:
        return np.zeros((0, 1, 1), np.float32), np.zeros((0, N_TARGETS), np.int64), np.array([], dtype=object)
    return np.stack(X), np.stack(Y), np.array(G, dtype=object)
