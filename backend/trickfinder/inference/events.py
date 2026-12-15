"""Jump events: one call per jump.

`EventAnalyzer.push(keypoints, cam)` runs once per frame. It keeps a short
history, scores airborne evidence (phases.air_evidence), and drives a small
state machine:

    idle (no skier) / riding  --flight evidence-->  airborne
    airborne  --no evidence for merge_gap-->  landing (hold LAND_HOLD_S)
    landing   --hold elapsed-->  ONE final decision, then riding again

Brief evidence dropouts mid-air (a wobble, a missed pose) are merged into the
same event; a new event can only start after the skier has been grounded for
REARM_S. The final decision is either a `call` or, when the predictor says it
was not really a jump, a `no_trick`.

Events emitted:
    {"type": "phase", "phase": "idle|riding|airborne|landing", "frame": i}
    {"type": "partial", "event_id", "frame", ...Prediction}       while airborne
    {"type": "call" | "no_trick", "event_id", "frame", "air": [a, b], ...Prediction}
"""

from __future__ import annotations

import itertools
import uuid
from collections import deque

import numpy as np

from ..features.camera import accumulate
from ..phases import AirParams, air_evidence
from ..pose.keypoints import NUM_KP
from .heuristics import HeuristicPredictor

BUFFER_S = 14.0
EVIDENCE_WINDOW_S = 4.0
LAND_HOLD_S = 0.5
REARM_S = 0.8
LOST_S = 0.4
ENTER_S = 0.12
PRE_CONTEXT_S = 0.6
POST_CONTEXT_S = 0.4
JUMP_THRESHOLD = 0.6

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


class EventAnalyzer:
    def __init__(self, fps: float, predictor=None, partial_every: int = 3,
                 params: AirParams | None = None):
        self.fps = fps
        self.predictor = predictor or HeuristicPredictor()
        self.live = HeuristicPredictor()
        self.partial_every = partial_every
        self.p = params or AirParams()
        self.h = max(7, int(round(self.p.win_s * fps)) | 1) // 2   # evidence lag (frames)
        self._ids = itertools.count(1)
        self._prefix = uuid.uuid4().hex[:6]
        self.frame = -1               # absolute frame count; never reset (event times depend on it)
        self._reset_buffers()
        self.phase = "idle"

    # -- buffers --------------------------------------------------------------
    def _reset_buffers(self) -> None:
        n = int(BUFFER_S * self.fps)
        self.kp: deque[np.ndarray] = deque(maxlen=n)
        self.cam: deque[np.ndarray] = deque(maxlen=n)
        self.seen: deque[bool] = deque(maxlen=n)
        self.flag: deque[bool] = deque(maxlen=n)   # airborne evidence per frame (final once lagged)
        self.missing_run = 0
        self.event_id: str | None = None
        self.air_start = self.last_air = self.land_at = None
        self.enter_run = 0
        self.grounded_since = -10 ** 9
        self.processed = self.frame

    def _bi(self, frame: int) -> int:
        """absolute frame -> buffer index"""
        return frame - (self.frame - len(self.kp) + 1)

    def _set_phase(self, phase: str, events: list) -> None:
        if phase != self.phase:
            self.phase = phase
            events.append({"type": "phase", "phase": phase, "frame": self.frame})

    # -- main -----------------------------------------------------------------
    def push(self, kp: np.ndarray | None, cam: np.ndarray | None = None) -> list[dict]:
        """`cam`: camera step for this frame (2x3, this frame -> previous frame),
        as measured by features.camera.CameraMotion. Accumulated only inside
        short analysis windows, so estimation drift can't build up."""
        self.frame += 1
        events: list[dict] = []
        if kp is None:
            self.missing_run += 1
            fill = self.kp[-1].copy() if self.kp else np.zeros((NUM_KP, 3), np.float32)
            fill[:, 2] = 0
            self.kp.append(fill)
        else:
            self.missing_run = 0
            self.kp.append(np.asarray(kp, np.float32))
        self.cam.append(IDENTITY if cam is None else np.asarray(cam, np.float32))
        self.seen.append(kp is not None)
        self.flag.append(False)

        lost = self.missing_run > LOST_S * self.fps
        if self.phase in ("airborne", "landing"):
            if lost:
                if self.phase == "airborne":
                    self.land_at = self.frame
                    self.last_air = self.frame - self.missing_run
                return events + self._finish()
        elif lost:
            self._set_phase("idle", events)
            return events
        elif kp is not None and self.phase == "idle":
            self._set_phase("riding", events)

        if sum(itertools.islice(reversed(self.seen), 0, int(self.fps))) < 4:
            return events
        if self.frame % 2 == 0 or self.phase != "riding":
            self._update_evidence()        # every other frame while riding: half the cost
            settled = self.frame - self.h  # newest frame whose evidence is final
            # Step through every frame that became final since last time, so
            # skipping an update never breaks a run of evidence.
            for d in range(max(self.processed + 1, settled - 4 * self.h), settled + 1):
                if d >= 0 and self._bi(d) >= 0:
                    self._step(d, events)
            self.processed = max(self.processed, settled)

        if self.phase == "airborne" and self.air_start is not None \
                and (self.frame - self.air_start) % self.partial_every == 0:
            seg, cam, (a, b) = self._segment(self.air_start, self.frame + 1)
            pred = self.live.predict(seg, self.fps, (a, b), partial=True, cam=cam)
            events.append({"type": "partial", "event_id": self.event_id, "frame": self.frame,
                           **pred.to_dict()})
        if self.phase == "landing" and self.frame >= self.land_at:
            events += self._finish()
        return events

    def _step(self, d: int, events: list) -> None:
        """Advance the riding/airborne state machine by one settled frame `d`."""
        airborne = self.flag[self._bi(d)]
        if self.phase == "riding":
            rearmed = d - self.grounded_since >= REARM_S * self.fps
            self.enter_run = self.enter_run + 1 if (airborne and rearmed) else 0
            if self.enter_run >= max(2, int(ENTER_S * self.fps)):
                self.event_id = f"{self._prefix}-{next(self._ids)}"
                a = d   # back-fill to the start of this evidence run
                while self._bi(a - 1) >= 0 and self.flag[self._bi(a - 1)]:
                    a -= 1
                self.air_start, self.last_air = a, d
                self._set_phase("airborne", events)
        elif self.phase == "airborne":
            if airborne:
                self.last_air = d
            too_long = d - self.air_start > self.p.max_air_s * self.fps
            if d - self.last_air > self.p.merge_gap_s * self.fps or too_long:
                self.land_at = self.last_air + int(LAND_HOLD_S * self.fps)
                self._set_phase("landing", events)

    def _update_evidence(self) -> None:
        n = min(len(self.kp), int(EVIDENCE_WINDOW_S * self.fps))
        kp = np.stack(list(itertools.islice(self.kp, len(self.kp) - n, len(self.kp))))
        cam = accumulate(np.stack(list(itertools.islice(self.cam, len(self.cam) - n, len(self.cam)))))
        ev = air_evidence(kp, self.fps, cam, self.p)
        # Overwrite the flags this window can see (frames older than the
        # window keep their last value).
        for j in range(n):
            self.flag[len(self.flag) - n + j] = bool(ev.airborne[j])

    def _segment(self, start: int, end: int):
        pre = int(PRE_CONTEXT_S * self.fps)
        s = max(0, self._bi(start) - pre)
        e = min(len(self.kp), self._bi(end) + int(POST_CONTEXT_S * self.fps))
        kp = np.stack(list(self.kp)[s:e])
        cam = accumulate(np.stack(list(self.cam)[s:e]))
        return kp, cam, (self._bi(start) - s, self._bi(end) - s)

    def _finish(self) -> list[dict]:
        events: list[dict] = []
        if self.air_start is not None:
            end = min(self.last_air + 1, self.frame + 1)
            a_buf = self._bi(self.air_start)
            if a_buf >= 0 and end - self.air_start >= 2:
                seg, cam, (a, b) = self._segment(self.air_start, end)
                pred = self.predictor.predict(seg, self.fps, (a, b), cam=cam)
                kind = "call" if pred.jump_prob >= JUMP_THRESHOLD else "no_trick"
                events.append({"type": kind, "event_id": self.event_id, "frame": self.frame,
                               "air": [self.air_start, end], **pred.to_dict()})
        self.air_start = self.last_air = self.land_at = self.event_id = None
        self.enter_run = 0
        self.grounded_since = self.frame
        self._set_phase("riding" if self.missing_run == 0 else "idle", events)
        return events

    def flush(self) -> list[dict]:
        if self.phase in ("airborne", "landing"):
            return self._finish()
        return []

    def cut(self) -> list[dict]:
        """Hard cut to a new shot: settle any open event, then start fresh."""
        events = self.flush()
        phase = self.phase
        self._reset_buffers()
        self.phase = phase
        return events


def segment_offline(kp: np.ndarray, fps: float, steps: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Jump windows in a fully observed clip, using the live event logic.
    `steps`: per-frame camera steps (frame -> previous frame), or None."""
    from .types import Prediction
    from ..taxonomy import TrickComponents

    class _Accept:
        def predict(self, kp, fps, air, partial=False, cam=None):
            return Prediction(TrickComponents(), {}, 1.0, jump_prob=1.0)

    an = EventAnalyzer(fps, predictor=_Accept(), partial_every=10 ** 9)
    an.live = an.predictor
    out = []
    for i in range(len(kp)):
        c = None if steps is None else steps[i]
        for e in an.push(kp[i] if kp[i, :, 2].mean() > 0.05 else None, c):
            if e["type"] == "call":
                out.append(tuple(e["air"]))
    out += [tuple(e["air"]) for e in an.flush() if e["type"] == "call"]
    return out
