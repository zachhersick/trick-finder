"""Glue between per-frame observations and the trick analyzers.

`SceneRunner.push(FrameObs)` tracks every person (inference/tracking.py) and
runs one EventAnalyzer per track. **The athlete is whoever actually jumps**:
the track whose analyzer goes airborne. An operator can lock onto a person
(`select_at`), after which only that person's jumps are called.

Live sessions, recorded-video analysis and offline evaluation all go through
here, so they behave the same.
"""

from __future__ import annotations

import numpy as np

from .frames import FrameObs

I2x3 = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
OVERLAP_KEEP_S = 3.0
SETTLE_S = 0.5             # calls wait this long so a duplicate from another track can merge
SAME_JUMP_GAP_S = 0.6      # flights closer than this (or overlapping) are the same jump
HISTORY_S = 15.0
# A call must come from the *featured* skier: the person the camera is
# framing. Over the jump they were the biggest person in shot, or kept
# roughly centred (camera following them). Background riders on rails and
# people standing around don't qualify.
FEATURED_SIZE_RATIO = 0.6
FEATURED_CENTRE = 0.3      # |centre - frame centre| / frame width


class SceneRunner:
    def __init__(self, fps: float, width: int, height: int, predictor=None):
        self.fps, self.width, self.height = fps, width, height
        self.predictor = predictor
        self.frame = -1
        from .tracking import MultiTracker
        self.tracker = MultiTracker(width, height)
        self.analyzers: dict[int, object] = {}
        self.start: dict[int, int] = {}          # analyzer creation frame (its frame 0)
        self.locked: int | None = None
        self.athlete: int | None = None
        self._phase = "idle"
        self._recent: list[dict] = []            # emitted calls, for de-duplication
        self._pending: list[dict] = []           # calls waiting SETTLE_S before release
        self.view: dict[int, np.ndarray] = {}    # track id -> box, this frame
        self.mapping: dict[int, int] = {}        # track id -> detection index, this frame
        self.hist: list[tuple[int, dict[int, np.ndarray]]] = []   # (frame, {tid: box}) recent

    # -- operator control -----------------------------------------------------
    def select_at(self, x: float, y: float) -> int | None:
        """Lock onto the person at (x, y) in frame pixels. Returns the track id."""
        tid = self.tracker.track_at(x, y)
        if tid is not None:
            self.locked = tid
            self.athlete = tid
        return tid

    def unlock(self) -> None:
        self.locked = None

    @property
    def phase(self) -> str:
        return self._phase

    # -- main -----------------------------------------------------------------
    def push(self, obs: FrameObs) -> tuple[list[dict], np.ndarray | None, np.ndarray | None]:
        self.frame += 1
        from .events import EventAnalyzer

        raw: list[dict] = []
        if obs.cut:
            for tid, an in self.analyzers.items():
                raw += self._tag(an.cut(), tid)
            self.tracker.cut()
        mapping = self.tracker.update(obs.boxes, obs.app)
        self.mapping = mapping
        step = I2x3 if obs.cut else obs.cam
        for tid in mapping:
            if tid not in self.analyzers:
                self.analyzers[tid] = EventAnalyzer(self.fps, predictor=self.predictor)
                self.start[tid] = self.frame
        for tid, an in list(self.analyzers.items()):
            kp = obs.poses[mapping[tid]] if tid in mapping else None
            raw += self._tag(an.push(kp, step), tid)
            if tid not in self.tracker.tracks and an.phase in ("idle", "riding"):
                del self.analyzers[tid]   # person gone and nothing in progress

        raw += self._release()
        self._pick_athlete(mapping)
        self.view = {tid: self.tracker.tracks[tid].box.copy() for tid in mapping}
        self.hist.append((self.frame, dict(self.view)))
        if len(self.hist) > HISTORY_S * self.fps:
            self.hist.pop(0)
        events = self._filter(raw)

        phase = "idle"
        if self.athlete in self.analyzers:
            phase = self.analyzers[self.athlete].phase
        elif mapping:
            phase = "riding"
        if phase != self._phase:
            self._phase = phase
            events.insert(0, {"type": "phase", "phase": phase, "frame": self.frame,
                              "track_id": self.athlete})

        kp = box = None
        if self.athlete in mapping:
            kp = obs.poses[mapping[self.athlete]]
            box = obs.boxes[mapping[self.athlete]]
        return events, kp, box

    def flush(self) -> list[dict]:
        raw = []
        for tid, an in self.analyzers.items():
            raw += self._tag(an.flush(), tid)
        out = self._filter(raw)
        out += [{**e, "_released": True} for e in self._pending]
        self._pending = []
        return [{k: v for k, v in e.items() if k != "_released"} for e in out]

    def _same_jump(self, a: dict, b: dict) -> bool:
        gap = max(a["air"][0], b["air"][0]) - min(a["air"][1], b["air"][1])
        return gap <= SAME_JUMP_GAP_S * self.fps

    def _release(self) -> list[dict]:
        """Pending calls whose settle time has passed (already filtered)."""
        ready = [e for e in self._pending if self.frame >= e["frame"] + SETTLE_S * self.fps]
        self._pending = [e for e in self._pending if e not in ready]
        self._recent = [c for c in self._recent
                        if self.frame - c["frame"] < OVERLAP_KEEP_S * self.fps] + ready
        return [{**e, "_released": True} for e in ready]

    # -- internals --------------------------------------------------------------
    def _tag(self, events: list[dict], tid: int) -> list[dict]:
        off = self.start.get(tid, 0)
        for e in events:
            e["track_id"] = tid
            if "frame" in e:
                e["frame"] += off
            if "air" in e:
                e["air"] = [e["air"][0] + off, e["air"][1] + off]
        return events

    def _pick_athlete(self, mapping: dict[int, int]) -> None:
        if self.locked is not None:
            # The operator's choice holds until they release it, even while the
            # person is out of shot (they may come back, or be re-identified by
            # their jacket after a cut).
            self.athlete = self.locked if self.locked in mapping else None
            return
        flying = [tid for tid, an in self.analyzers.items() if an.phase in ("airborne", "landing")]
        if flying:
            if self.athlete not in flying:
                self.athlete = flying[0]
            return
        if self.athlete in mapping:
            return
        if mapping:   # nobody jumping: show the biggest person
            boxes = {tid: self.tracker.tracks[tid].box for tid in mapping}
            self.athlete = max(boxes, key=lambda t: (boxes[t][2] - boxes[t][0]) * (boxes[t][3] - boxes[t][1]))
        else:
            self.athlete = None

    def _filter(self, raw: list[dict]) -> list[dict]:
        out = []
        for e in raw:
            t = e["type"]
            if t == "phase":
                continue                      # the scene reports the athlete's phase itself
            if t == "partial":
                if e["track_id"] == self.athlete:
                    out.append(e)
                continue
            if t == "call" and e.pop("_released", False):
                out.append(e)
                continue
            if t == "call":
                if self.locked is not None and e["track_id"] != self.locked:
                    out.append({**e, "type": "no_trick", "reason": "not the selected athlete"})
                    continue
                if self.locked is None and not self._featured(e["track_id"], *e["air"]):
                    out.append({**e, "type": "no_trick", "reason": "not the featured skier"})
                    continue
                # Same jump already released, or waiting? Keep one call per jump.
                if any(self._same_jump(c, e) for c in self._recent):
                    out.append({**e, "type": "no_trick", "reason": "same jump seen on another track"})
                    continue
                twin = next((c for c in self._pending if self._same_jump(c, e)), None)
                if twin is not None:
                    keep, drop = (twin, e) if twin["jump_prob"] >= e["jump_prob"] else (e, twin)
                    if keep is e:
                        self._pending.remove(twin)
                        self._pending.append(e)
                    out.append({**drop, "type": "no_trick", "reason": "same jump seen on another track"})
                    continue
                self._pending.append(e)
                continue
            out.append(e)
        return out

    def _featured(self, tid: int, a: int, b: int) -> bool:
        """Was this person the one the camera framed during frames [a, b)?"""
        frames = [boxes for f, boxes in self.hist if a <= f < b and tid in boxes]
        if not frames:
            return True   # no history (e.g. single-person sources): nothing to compare against
        size_ok = centre_ok = 0
        for boxes in frames:
            h = {k: v[3] - v[1] for k, v in boxes.items()}
            if h[tid] >= FEATURED_SIZE_RATIO * max(h.values()):
                size_ok += 1
            cx = (boxes[tid][0] + boxes[tid][2]) / 2
            if abs(cx - self.width / 2) <= FEATURED_CENTRE * self.width:
                centre_ok += 1
        n = len(frames)
        return size_ok / n >= 0.5 or centre_ok / n >= 0.7


def athlete_sequence(obs: list[FrameObs], fps: float, width: int, height: int, i0: int, i1: int,
                     warmup_s: float = 1.0):
    """Keypoints + camera steps of *the athlete* over frames [i0, i1).

    Runs the full multi-person scene over the window (plus a short warm-up)
    and returns the person whose jump event is strongest; if nobody jumps,
    the person visible longest. Used to turn a labelled time range into a
    one-person training sequence.
    """
    start = max(0, i0 - int(warmup_s * fps))
    runner = SceneRunner(fps, width, height)
    per_track: dict[int, dict[int, np.ndarray]] = {}
    best: dict[int, float] = {}
    steps = []
    for i in range(start, min(i1, len(obs))):
        events, _, _ = runner.push(obs[i])
        for e in events:
            if e["type"] in ("call", "no_trick") and "jump_prob" in e:
                best[e["track_id"]] = max(best.get(e["track_id"], 0), e["jump_prob"])
        if i >= i0:
            steps.append(I2x3 if obs[i].cut else obs[i].cam)
            for tid, di in runner.mapping.items():
                per_track.setdefault(tid, {})[i] = obs[i].poses[di]
    for e in runner.flush():
        if e["type"] in ("call", "no_trick") and "jump_prob" in e:
            best[e["track_id"]] = max(best.get(e["track_id"], 0), e["jump_prob"])
    if not per_track:
        return None
    tid = max(best, key=best.get) if best else max(per_track, key=lambda t: len(per_track[t]))
    if tid not in per_track:
        tid = max(per_track, key=lambda t: len(per_track[t]))
    kp = np.stack([per_track[tid].get(i, np.zeros((26, 3), np.float32)) for i in range(i0, i0 + len(steps))])
    return kp, np.stack(steps), tid
