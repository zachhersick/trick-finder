"""One trick per clip.

`split_video` turns a recorded video's analysis into clips that each hold
exactly one jump:
  - every *call* event (real jump, not a no_trick) becomes one clip, from
    ~PAD_S before takeoff to ~PAD_S after landing;
  - the clip is clamped so it never reaches into a neighbouring jump
    (midpoint between jumps) or across a shot cut;
  - then it is **verified**: the scene is re-run on just that range and must
    find exactly one jump. 0 or 2+ -> dropped.

`count_jumps` is the same check, used for any clip (manual clips, the
`check-clips` clean-up, spoken-call linking).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.jobs import analyse, load_result
from ..inference.frames import cache_ok, cache_path, load_cache
from ..inference.registry import load_predictor
from ..inference.scene import SceneRunner
from ..store import Store
from .cut import cut_clip

PAD_S = 1.0
WARMUP_S = 1.5        # analysis context before the range (not counted)
MIN_CLIP_S = 1.0


def _load(store: Store, video_id: str):
    p = cache_path(store.dir, video_id)
    if not cache_ok(p):
        raise ValueError(f"{video_id}: not cached (trickfinder cache-video --video {video_id})")
    return load_cache(p)


def count_jumps(store: Store, video_id: str, t0: float, t1: float, cache=None, predictor=None) -> list[dict]:
    """Jumps (call events) whose flight overlaps [t0, t1] when the scene is
    run on that range alone (plus warm-up)."""
    fps, w, h, t, obs = cache or _load(store, video_id)
    i0 = int(np.searchsorted(t, t0 - WARMUP_S))
    i1 = int(np.searchsorted(t, t1 + 0.6))       # let a landing inside the range settle
    runner = SceneRunner(fps, w, h, predictor=predictor or load_predictor())
    runner.frame = i0 - 1          # so event frame numbers are cache indices
    calls = []
    n = len(t)
    for i in range(i0, min(i1, n)):
        calls += [e for e in runner.push(obs[i])[0] if e["type"] == "call"]
    calls += [e for e in runner.flush() if e["type"] == "call"]
    out = []
    for e in calls:
        a = float(t[min(e["air"][0], n - 1)]); b = float(t[min(e["air"][1], n - 1)])
        if min(b, t1) > max(a, t0):
            out.append({**e, "t0": a, "t1": b})
    return out


def clip_range(events: list[dict], k: int, cuts: list[float], fps: float, pad: float = PAD_S) -> tuple[float, float]:
    """Clip bounds around jump k: padded, but never into a neighbouring jump or across a cut."""
    ev = events[k]
    s, e = ev["t0"] - pad, ev["t1"] + pad
    if k > 0:
        s = max(s, (events[k - 1]["t1"] + ev["t0"]) / 2)
    if k + 1 < len(events):
        e = min(e, (ev["t1"] + events[k + 1]["t0"]) / 2)
    before = [c for c in cuts if c <= ev["t0"]]
    after = [c for c in cuts if c > ev["t1"]]
    if before:
        s = max(s, before[-1])
    if after:
        e = min(e, after[0] - 1.0 / fps)
    return max(0.0, s), e


@dataclass
class SplitReport:
    video_id: str
    kept: list
    dropped: list


def split_video(store: Store, video_id: str, pad: float = PAD_S, cut_files: bool = True) -> SplitReport:
    result = load_result(store, video_id) or analyse(video_id, store)
    cache = _load(store, video_id)
    fps, _, _, t, obs = cache
    cuts = [float(t[i]) for i, o in enumerate(obs) if o.cut]
    events = sorted(result["events"], key=lambda e: e["t0"])
    existing = [c for c in store.clips() if c["video_id"] == video_id and c["status"] != "rejected"]
    predictor = load_predictor()
    kept, dropped = [], []
    for k, ev in enumerate(events):
        s, e = clip_range(events, k, cuts, fps, pad)
        if e - s < MIN_CLIP_S:
            dropped.append({"event": ev["id"], "t0": ev["t0"], "reason": "too little room between jumps/cuts"})
            continue
        if any(min(e, c["end"]) - max(s, c["start"]) > 0.5 * (e - s) for c in existing):
            dropped.append({"event": ev["id"], "t0": ev["t0"], "reason": "already a clip here"})
            continue
        found = count_jumps(store, video_id, s, e, cache=cache, predictor=predictor)
        if len(found) != 1:
            dropped.append({"event": ev["id"], "t0": ev["t0"], "reason": f"{len(found)} jumps in range"})
            continue
        note = (f"Auto-split, one jump. Trick is the model's {'call' if ev['certain'] else 'best guess'}: "
                f"confirm or fix it.")
        cid = store.add_clip(video_id, s, e, ev["components"], transcript=note, origin="split")
        clip = next(c for c in store.clips() if c["id"] == cid)
        if cut_files:
            cut_clip(store, clip)
        kept.append({"clip": cid, "t0": round(s, 2), "t1": round(e, 2), "guess": ev["guess"]})
    return SplitReport(video_id, kept, dropped)


def check_clips(store: Store, fix: bool = False) -> list[dict]:
    """Every clip in the queue must hold exactly one jump.

    2+ jumps is a definite mix of tricks: with `fix` the clip is rejected.
    0 jumps usually means the detector missed a real jump (fast pans, slow
    motion, tiny skier), so the clip is flagged for a person to look at rather
    than thrown away. Clip files are always left alone."""
    report = []
    caches: dict[str, tuple] = {}
    predictor = load_predictor()
    for c in store.clips():
        if c["status"] == "rejected":
            continue
        vid = c["video_id"]
        if vid not in caches:
            try:
                caches[vid] = _load(store, vid)
            except ValueError as exc:
                report.append({"clip": c["id"], "video": vid, "jumps": None, "action": str(exc)})
                continue
        n = len(count_jumps(store, vid, c["start"], c["end"], cache=caches[vid], predictor=predictor))
        action = "ok"
        if n >= 2:
            action = "rejected" if fix else "would reject"
            if fix:
                store.update_clip(c["id"], status="rejected")
        elif n == 0:
            action = "flag: detector found no jump, check by eye"
        report.append({"clip": c["id"], "video": vid, "start": round(c["start"], 1),
                       "end": round(c["end"], 1), "jumps": n, "action": action})
    return report
