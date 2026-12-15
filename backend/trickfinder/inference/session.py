"""One analysis session: read a source, run pose + analyzer, emit events.

Sources (dicts, as sent by the dashboard):
    {"kind": "webcam", "index": 0}
    {"kind": "url", "url": "rtsp://... | http://...mp4"}
    {"kind": "synthetic", "calls": ["japan three", ...]}   no camera needed

`Session.run()` is a blocking generator; the API runs it in a worker thread.
"""

from __future__ import annotations

import base64
import threading
import time
from collections import OrderedDict
from typing import Iterator

import cv2
import numpy as np

from ..store import Store
from ..synth.render import background, draw_frame
from ..synth.skier import generate
from ..taxonomy import parse_call
from .frames import FrameObs, FrameProcessor
from .scene import SceneRunner
from ..features.camera import IDENTITY
from .registry import load_predictor

DISPLAY_W = 960


def _jpeg(img: np.ndarray, width: int = DISPLAY_W, quality: int = 72) -> tuple[bytes, float]:
    h, w = img.shape[:2]
    s = min(1.0, width / w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes(), s


class _LatestFrameReader:
    """For live sources: always hand out the newest frame, drop the rest."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap, self.frame, self.ok = cap, None, True
        self.cond = threading.Condition()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.ok:
            ok, f = self.cap.read()
            with self.cond:
                self.ok, self.frame = ok, f
                self.cond.notify_all()

    def read(self, timeout: float = 2.0):
        with self.cond:
            self.cond.wait(timeout)
            f, self.frame = self.frame, None
            return (f is not None), f


class Session:
    def __init__(self, source: dict, store: Store, pose_mode: str = "lightweight"):
        self.source = source
        self.store = store
        self.pose_mode = pose_mode
        self.stop_event = threading.Event()
        self.predictor = load_predictor()
        self._select: tuple[float, float] | None = None   # pending click, frame pixels
        self._unlock = False
        self._recorder = None

    def stop(self) -> None:
        self.stop_event.set()

    def select(self, x: float, y: float) -> None:
        """Operator clicked a person (display coords are converted by the caller)."""
        self._select = (x, y)

    def unlock(self) -> None:
        self._unlock = True

    # -- sources: each yields (frame_bgr, FrameObs, fps) ------------------------
    def _synthetic_frames(self):
        calls = self.source.get("calls") or ["japan three", "switch seven mute", "dub ten tail"]
        rng = np.random.default_rng(self.source.get("seed"))
        clips = [generate(parse_call(c), seed=int(rng.integers(1e9)), fps=30, noise=0.4) for c in calls]
        bg = background(1280, 720)
        centre = np.array([640, 380])
        for clip in clips:
            # Frame it like a filmer: follow the skier smoothly, ~300 px tall.
            # The follow (and the clip's own camera) is reported as camera
            # motion, exactly what CameraMotion would measure on real video.
            kp = clip.kp.copy()
            hip = kp[:, 19, :2]
            k = 9
            follow = np.stack([np.convolve(np.pad(hip[:, j], k // 2, mode="edge"), np.ones(k) / k, "valid")
                               for j in range(2)], 1)
            sc = 300 / max(np.median(np.ptp(kp[:, :, 1], axis=1)), 1)
            kp[:, :, :2] = (kp[:, :, :2] - follow[:, None, :]) * sc + centre
            offset = (follow + clip.cam[:, :, 2]) * sc        # display -> stabilised shift
            clip.kp = kp
            # A few frames of the skier riding in before the jump, so the
            # analyzer has context, then the trick, then a gap.
            for i in range(len(kp)):
                box = np.array([[kp[i, :, 0].min(), kp[i, :, 1].min(), kp[i, :, 0].max(), kp[i, :, 1].max()]],
                               np.float32)
                step = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
                if i > 0:
                    step[:, 2] = offset[i] - offset[i - 1]
                yield draw_frame(clip, i, bg), FrameObs(box, kp[i][None], step, i == 0), clip.fps
            empty = FrameObs(np.zeros((0, 4), np.float32), np.zeros((0, 26, 3), np.float32), IDENTITY, False)
            for _ in range(int(clip.fps * 1.2)):  # pause between hits
                yield bg, empty, clip.fps

    def _capture_frames(self, cap: cv2.VideoCapture):
        """Live feed: always analyse the newest frame (older ones are dropped)."""
        proc = FrameProcessor(self.pose_mode)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1 <= fps <= 240):
            fps = 30.0
        reader = _LatestFrameReader(cap)
        while not self.stop_event.is_set():
            ok, frame = reader.read()
            if not ok or frame is None:
                break
            yield frame, proc(frame), fps
        reader.ok = False
        cap.release()

    def _frames(self):
        kind = self.source.get("kind")
        if kind == "synthetic":
            return self._synthetic_frames(), True, None
        if kind == "webcam":
            return self._capture_frames(cv2.VideoCapture(int(self.source.get("index", 0)))), True, None
        if kind == "url":
            return self._capture_frames(cv2.VideoCapture(self.source["url"])), True, None
        raise ValueError(f"unknown source kind {kind!r}")

    # -- main loop ------------------------------------------------------------
    def run(self) -> Iterator[dict]:
        frames, live, video_id = self._frames()
        runner = None
        thumbs: OrderedDict[int, bytes] = OrderedDict()
        t0 = time.perf_counter()
        stamps: list[float] = []
        synthetic = self.source.get("kind") == "synthetic"
        for frame, obs, fps in frames:
            if self.stop_event.is_set():
                break
            now = time.perf_counter()
            stamps.append(now)
            if runner is None:
                if live and not synthetic:
                    # Live: analyse at the rate frames actually arrive.
                    if len(stamps) < 10:
                        continue
                    fps = min(fps, (len(stamps) - 1) / (stamps[-1] - stamps[0]))
                h, w = frame.shape[:2]
                runner = SceneRunner(fps, w, h, predictor=self.predictor)
                yield {"type": "meta", "fps": fps, "width": w, "height": h,
                       "predictor": getattr(self.predictor, "name", "heuristic"),
                       "source": self.source.get("kind")}
                t0 = now
                frame_no = 0
            if self._select is not None:
                x, y = self._select
                self._select = None
                tid = runner.select_at(x, y)
                yield {"type": "selected", "track_id": tid}
            if self._unlock:
                self._unlock = False
                runner.unlock()
                yield {"type": "selected", "track_id": None}
            if self.source.get("record") and not synthetic:
                self._record(frame, fps)
            jpg, s = _jpeg(frame)
            self.display_scale = s
            thumbs[frame_no] = _jpeg(frame, 320, 70)[0]
            while len(thumbs) > int(16 * fps):
                thumbs.popitem(last=False)
            events, kp, _ = runner.push(obs)
            yield {
                "type": "frame", "frame": frame_no, "t": frame_no / fps,
                "image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode(),
                "pose": None if kp is None else np.round(kp * [s, s, 1], 1).tolist(),
                "phase": runner.phase,
                "athlete": getattr(runner, "athlete", None),
                "locked": getattr(runner, "locked", None),
                "tracks": [{"id": tid, "box": np.round(b * s, 1).tolist()}
                           for tid, b in getattr(runner, "view", {}).items()],
            }
            for e in events:
                yield self._record_call(e, fps, video_id, thumbs) if e["type"] == "call" else e
            frame_no += 1
            if not live or synthetic:
                # Play back no faster than real time so it reads like video.
                lag = frame_no / fps - (time.perf_counter() - t0)
                if lag > 0:
                    time.sleep(lag)
        if runner:
            for e in runner.flush():
                yield self._record_call(e, runner.fps, video_id, thumbs) if e["type"] == "call" else e
        saved = self._finish_recording()
        if saved:
            yield {"type": "recorded", "video": saved}
        yield {"type": "end"}

    # -- recording live sources so they can be scrubbed afterwards -----------
    def _record(self, frame: np.ndarray, fps: float) -> None:
        import subprocess

        from ..labeling.cut import ffmpeg_exe
        from ..store import new_id

        if self._recorder is None:
            h, w = frame.shape[:2]
            vid = new_id()
            path = self.store.dir / "videos" / f"{vid}.mp4"
            cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            self._recorder = (subprocess.Popen(cmd, stdin=subprocess.PIPE), vid, path, fps)
        proc = self._recorder[0]
        try:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError):
            pass

    def _finish_recording(self):
        if self._recorder is None:
            return None
        proc, vid, path, fps = self._recorder
        self._recorder = None
        try:
            proc.stdin.close()
            proc.wait(timeout=60)
        except Exception:
            return None
        if not path.exists():
            return None
        import time as _t
        self.store.add_video(str(path), title=f"Recording {_t.strftime('%Y-%m-%d %H:%M')}",
                             license="own", fps=fps, id=vid)
        return self.store.video(vid)

    def _record_call(self, e: dict, fps: float, video_id, thumbs) -> dict:
        a, b = e["air"]
        mid = (a + b) // 2
        thumb_path = None
        key = min(thumbs, key=lambda k: abs(k - mid)) if thumbs else None
        if key is not None:
            from ..store import new_id
            thumb_path = str(self.store.dir / "thumbs" / f"{new_id()}.jpg")
            with open(thumb_path, "wb") as f:
                f.write(thumbs[key])
        t_start, t_end = a / fps, b / fps
        cid = self.store.add_call(e, self.source.get("kind", ""), video_id, t_start, t_end, thumb_path)
        return {**e, "id": cid, "t_start": t_start, "t_end": t_end, "video_id": video_id,
                "thumb": f"/api/calls/{cid}/thumb" if thumb_path else None}
