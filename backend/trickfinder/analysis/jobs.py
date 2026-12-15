"""Background analysis of recorded videos, for the scrubbable player.

A job (1) caches detections/poses/camera motion for the whole file
(inference/frames.cache_video: the slow part, once per video) and then
(2) replays the cache through SceneRunner, which takes seconds, writing
`data/analysis/<video>.json`:

    {
      "video_id", "fps", "width", "height", "predictor", "athlete_lock",
      "frames": {"t": [...], "athlete": [...], "box": [[x1,y1,x2,y2]|null],
                 "pose": [[[x,y,c100]...]|null], "tracks": [[[id,x1,y1,x2,y2],...]]},
      "events": [{"id","t0","t1","lock_t","name","guess","certain","confidence",
                  "jump_prob","components","track_id","reads":[[t,guess,spin_live],...]}],
      "rejected": n
    }

Changing the athlete (operator click) only repeats step 2.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from ..inference.frames import cache_ok, cache_path, cache_video, load_cache
from ..inference.registry import load_predictor
from ..inference.scene import SceneRunner
from ..store import Store

FORMAT = 1


def analysis_path(data_dir: Path, video_id: str) -> Path:
    return Path(data_dir) / "analysis" / f"{video_id}.json"


def analyse(video_id: str, store: Store, athlete: dict | None = None, predictor=None,
            progress=None) -> dict:
    """Step 2: replay the cache through the scene. `athlete`: {"t", "x", "y"} in
    seconds / source-video pixels; the person there is locked from that time on."""
    fps, w, h, t, obs = load_cache(cache_path(store.dir, video_id))
    predictor = predictor or load_predictor()
    runner = SceneRunner(fps, w, h, predictor=predictor)
    F = {"t": [], "athlete": [], "box": [], "pose": [], "tracks": []}
    events: dict[str, dict] = {}
    reads: dict[str, list] = {}
    rejected = 0
    locked_done = athlete is None
    n = len(obs)

    def handle(evs):
        nonlocal rejected
        for e in evs:
            kind = e["type"]
            if kind == "partial":
                reads.setdefault(e["event_id"], []).append(
                    [round(float(t[min(e["frame"], n - 1)]), 3), e.get("guess", e["name"]), e["spin_live"]])
            elif kind == "no_trick":
                rejected += 1
            elif kind == "call":
                a, b = e["air"]
                events[e["event_id"]] = {
                    "id": e["event_id"], "track_id": e["track_id"],
                    "t0": round(float(t[min(a, n - 1)]), 3), "t1": round(float(t[min(b, n - 1)]), 3),
                    "lock_t": round(float(t[min(e["frame"], n - 1)]), 3),
                    "name": e["name"], "guess": e.get("guess", e["name"]), "certain": e.get("certain", True),
                    "confidence": e["confidence"], "jump_prob": e["jump_prob"],
                    "components": e["components"], "probs": e["probs"], "predictor": e["predictor"],
                }

    for i, o in enumerate(obs):
        evs, kp, box = runner.push(o)
        if not locked_done and t[i] >= athlete["t"]:
            # The tracker now knows this frame's people: lock whoever is under the click.
            runner.select_at(athlete["x"], athlete["y"])
            locked_done = True
        handle(evs)
        F["t"].append(round(float(t[i]), 3))
        F["athlete"].append(runner.athlete)
        F["box"].append(None if box is None else [round(float(v), 1) for v in box])
        F["pose"].append(None if kp is None else
                         [[round(float(x), 1), round(float(y), 1), int(c * 100)] for x, y, c in kp])
        F["tracks"].append([[tid] + [round(float(v), 1) for v in b] for tid, b in runner.view.items()])
        if progress and i % 200 == 0:
            progress(i / max(n, 1))
    handle(runner.flush())
    for eid, rs in reads.items():
        if eid in events:
            events[eid]["reads"] = rs
    out = {
        "format": FORMAT, "video_id": video_id, "fps": fps, "width": w, "height": h,
        "predictor": getattr(predictor, "name", "heuristic"), "athlete_lock": athlete,
        "frames": F, "events": sorted(events.values(), key=lambda e: e["t0"]), "rejected": rejected,
        "created_at": time.time(),
    }
    path = analysis_path(store.dir, video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    tmp.replace(path)
    _save_calls(store, video_id, out)
    return out


def _save_calls(store: Store, video_id: str, result: dict) -> None:
    """Mirror the analysis' jumps into the run sheet (replacing the last analysis)."""
    video = store.video(video_id)
    for c in store.calls(10_000):
        if c["video_id"] == video_id and c["source"] == "analysis":
            store.delete_call(c["id"])
    cap = cv2.VideoCapture(video["path"]) if video else None
    for e in result["events"]:
        thumb = None
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, (e["t0"] + e["t1"]) / 2 * 1000)
            ok, frame = cap.read()
            if ok:
                from ..store import new_id
                thumb = str(store.dir / "thumbs" / f"{new_id()}.jpg")
                small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
                cv2.imwrite(thumb, small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        store.add_call({**e, "probs": e.get("probs", {})}, "analysis", video_id, e["t0"], e["t1"], thumb)
    if cap is not None:
        cap.release()


@dataclass
class JobState:
    video_id: str
    status: str = "queued"       # queued | caching | analysing | done | error
    progress: float = 0.0        # 0..1 of the current status
    error: str | None = None
    started_at: float = 0.0


class AnalysisJobs:
    """One worker thread per video; the API polls `state()`."""

    def __init__(self, store: Store):
        self.store = store
        self.jobs: dict[str, JobState] = {}
        self.lock = threading.Lock()

    def state(self, video_id: str) -> dict:
        with self.lock:
            j = self.jobs.get(video_id)
        if j:
            return asdict(j)
        done = analysis_path(self.store.dir, video_id).exists()
        return asdict(JobState(video_id, "done" if done else "none", 1.0 if done else 0.0))

    def start(self, video_id: str, athlete: dict | None = None, force_cache: bool = False) -> dict:
        with self.lock:
            j = self.jobs.get(video_id)
            if j and j.status in ("queued", "caching", "analysing"):
                return asdict(j)
            j = JobState(video_id, "queued", started_at=time.time())
            self.jobs[video_id] = j
        threading.Thread(target=self._run, args=(j, athlete, force_cache), daemon=True).start()
        return asdict(j)

    def _run(self, j: JobState, athlete, force_cache) -> None:
        try:
            v = self.store.video(j.video_id)
            if not v:
                raise ValueError("unknown video")
            cp = cache_path(self.store.dir, j.video_id)
            if force_cache or not cache_ok(cp):
                j.status = "caching"
                cache_video(v["path"], cp, progress=lambda d, tot: setattr(j, "progress", d / max(tot, 1)))
            j.status, j.progress = "analysing", 0.0
            analyse(j.video_id, self.store, athlete, progress=lambda p: setattr(j, "progress", p))
            j.status, j.progress = "done", 1.0
        except Exception as exc:  # surfaced to the player
            j.status, j.error = "error", str(exc)[:300]


def load_result(store: Store, video_id: str) -> dict | None:
    p = analysis_path(store.dir, video_id)
    return json.loads(p.read_text()) if p.exists() else None


__all__ = ["AnalysisJobs", "analyse", "analysis_path", "load_result"]
