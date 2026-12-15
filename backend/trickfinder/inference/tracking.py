"""Track every person in frame, so the analysis can call the one who jumps.

Association per frame (greedy, lowest cost first):
    cost = 0.5 * (1 - IoU(predicted box, detection))
         + 0.35 * appearance distance (clothing colour, see frames.appearance)
         + 0.15 * centre distance / frame size
with a gate (some overlap, or close enough and similar-looking).

Shot cuts: tracks go dormant with their appearance remembered; a new person in
the next shot who looks the same (same jacket) gets the old id back, so a
replay angle of the same athlete stays the same athlete.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..pose.tracker import iou, plausible


def app_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Hellinger distance between two colour histograms, 0 (same) .. 1."""
    if a is None or b is None or a.sum() == 0 or b.sum() == 0:
        return 0.5
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(a * b)))))


@dataclass
class Track:
    id: int
    box: np.ndarray
    app: np.ndarray | None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    lost: int = 0
    bottom: list = field(default_factory=list)
    pov: bool = False

    def predicted(self) -> np.ndarray:
        return self.box + self.vel


class MultiTracker:
    def __init__(self, width: int, height: int, max_tracks: int = 6, max_lost: int = 20,
                 min_h: float = 40.0):
        self.W, self.H = width, height
        self.max_tracks, self.max_lost, self.min_h = max_tracks, max_lost, min_h
        self.tracks: dict[int, Track] = {}
        self.dormant: dict[int, np.ndarray] = {}   # id -> appearance, from earlier shots
        self._next = 1
        self._since_cut = 10 ** 9

    def cut(self) -> None:
        for t in self.tracks.values():
            if t.app is not None and t.hits >= 5:
                self.dormant[t.id] = t.app
        self.tracks = {}
        self._since_cut = 0

    def update(self, boxes: np.ndarray, app: np.ndarray | None = None) -> dict[int, int]:
        """Returns {track_id: detection index} for tracks seen this frame."""
        self._since_cut += 1
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        ok = plausible(boxes, self.W, self.H, self.min_h)
        dets = [i for i in range(len(boxes)) if ok[i]]
        diag = float(np.hypot(self.W, self.H))

        pairs = []
        for tid, t in self.tracks.items():
            pred = t.predicted()
            ious = iou(pred, boxes[dets]) if dets else np.zeros(0)
            for j, di in enumerate(dets):
                b = boxes[di]
                cdist = np.linalg.norm((pred[:2] + pred[2:]) / 2 - (b[:2] + b[2:]) / 2) / diag
                ad = app_distance(t.app, None if app is None else app[di])
                size = max(pred[3] - pred[1], b[3] - b[1]) / diag
                gate = ious[j] > 0.05 or (cdist < 2.5 * size + 0.03 and ad < 0.6)
                if gate:
                    pairs.append((0.5 * (1 - ious[j]) + 0.35 * ad + 0.15 * cdist, tid, di))
        pairs.sort()
        assigned: dict[int, int] = {}
        used = set()
        for _, tid, di in pairs:
            if tid in assigned or di in used:
                continue
            assigned[tid] = di
            used.add(di)

        for tid, t in list(self.tracks.items()):
            if tid in assigned:
                b = boxes[assigned[tid]]
                t.vel = 0.6 * t.vel + 0.4 * (b - t.box)
                t.box = b.copy()
                if app is not None and app[assigned[tid]].sum() > 0:
                    a = app[assigned[tid]]
                    t.app = a.copy() if t.app is None else 0.9 * t.app + 0.1 * a
                t.hits += 1
                t.lost = 0
                t.bottom = (t.bottom + [bool(b[3] >= 0.97 * self.H)])[-60:]
                if len(t.bottom) >= 20 and np.mean(t.bottom) > 0.7:
                    t.pov = True   # glued to the bottom edge: helmet-cam body/shadow
            else:
                t.lost += 1
                t.box = t.box + t.vel * 0.5
                if t.lost > self.max_lost:
                    del self.tracks[tid]

        for di in dets:
            if di in used or len(self.tracks) >= self.max_tracks:
                continue
            a = None if app is None else app[di]
            tid = self._revive(a) or self._new_id()
            self.tracks[tid] = Track(tid, boxes[di].copy(), None if a is None else a.copy())
            assigned[tid] = di
        return {tid: di for tid, di in assigned.items() if not self.tracks[tid].pov}

    def _new_id(self) -> int:
        tid = self._next
        self._next += 1
        return tid

    def _revive(self, a: np.ndarray | None) -> int | None:
        """Same-looking person shortly after a cut: same athlete, new angle."""
        if a is None or not self.dormant or self._since_cut > 30:
            return None
        live = set(self.tracks)
        best = min(((app_distance(a, v), k) for k, v in self.dormant.items() if k not in live), default=None)
        if best and best[0] < 0.3:
            return best[1]
        return None

    def track_at(self, x: float, y: float) -> int | None:
        """Smallest current box containing the point (the person clicked on)."""
        hits = [(float((t.box[2] - t.box[0]) * (t.box[3] - t.box[1])), tid)
                for tid, t in self.tracks.items()
                if t.lost == 0 and t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3]]
        return min(hits)[1] if hits else None
