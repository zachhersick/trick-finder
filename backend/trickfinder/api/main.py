"""HTTP + WebSocket API for the dashboard.

Run:  uvicorn trickfinder.api.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..analysis.jobs import AnalysisJobs, analysis_path
from ..inference.registry import load_predictor
from ..inference.session import Session
from ..labeling.cut import clip_path
from ..store import Store, new_id
from ..taxonomy import TrickComponents, compose_name, taxonomy_json

app = FastAPI(title="Trick Finder")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
store = Store()
jobs = AnalysisJobs(store)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


@app.get("/api/health")
def health():
    p = load_predictor()
    meta = getattr(p, "meta", {}) or {}
    return {"ok": True, "predictor": getattr(p, "name", "heuristic"),
            # Models trained on licensed footage carry who granted it and whether
            # commercial (broadcast) use is allowed.
            "commercial_use": meta.get("commercial_use", True),
            "provenance": meta.get("provenance")}


@app.get("/api/taxonomy")
def taxonomy():
    return taxonomy_json()


class ComposeBody(BaseModel):
    components: dict


@app.post("/api/compose")
def compose(body: ComposeBody):
    c = TrickComponents.from_dict(body.components).normalized()
    return {"name": compose_name(c), "components": c.to_dict()}


# -- videos -----------------------------------------------------------------
@app.get("/api/videos")
def list_videos():
    return store.videos()


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...), title: str = Form(""),
                       license: str = Form("own")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"unsupported file type {ext or '(none)'}")
    vid = new_id()
    path = store.dir / "videos" / f"{vid}{ext}"
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    if store.is_blocked_file(path):
        path.unlink(missing_ok=True)   # we never keep a copy of blocked footage
        raise HTTPException(451, "This video is on the do-not-use list (no rights to this footage).")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "could not decode video")
    store.add_video(str(path), title=title or (file.filename or vid), license=license,
                    fps=fps, duration=(n / fps if fps else 0), id=vid)
    return store.video(vid)


# -- recorded-video analysis (scrubbable player) ---------------------------------
class AthleteBody(BaseModel):
    t: float | None = None
    x: float | None = None
    y: float | None = None
    clear: bool = False


@app.post("/api/videos/{vid}/analyze")
def analyze_video(vid: str, body: AthleteBody | None = None):
    if not store.video(vid):
        raise HTTPException(404)
    athlete = None if (body is None or body.clear or body.t is None) else body.model_dump(exclude={"clear"})
    return jobs.start(vid, athlete)


@app.get("/api/videos/{vid}/analysis")
def analysis_status(vid: str):
    if not store.video(vid):        # unknown or on the do-not-use list
        raise HTTPException(404)
    return jobs.state(vid)


@app.get("/api/videos/{vid}/analysis/result")
def analysis_result(vid: str):
    if not store.video(vid):        # unknown or on the do-not-use list
        raise HTTPException(404)
    p = analysis_path(store.dir, vid)
    if not p.exists():
        raise HTTPException(404, "not analysed yet")
    # Re-analysis rewrites this file: never let the browser reuse an old copy.
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "no-store"})


@app.post("/api/videos/{vid}/athlete")
def set_athlete(vid: str, body: AthleteBody):
    """Operator clicked a person at (x, y) source pixels, time t: call only their jumps.
    Re-uses the cache, so it only takes seconds."""
    if not store.video(vid):
        raise HTTPException(404)
    if body.clear:
        return jobs.start(vid, None)
    if body.t is None or body.x is None or body.y is None:
        raise HTTPException(400, "t, x and y are required")
    return jobs.start(vid, body.model_dump(exclude={"clear"}))


@app.post("/api/videos/{vid}/split")
def split(vid: str):
    """Analysed video -> one-trick clips in the Label queue (each verified to hold one jump)."""
    from ..labeling.split import split_video
    if not store.video(vid):
        raise HTTPException(404)
    if not analysis_path(store.dir, vid).exists():
        raise HTTPException(409, "analyse the video first")
    r = split_video(store, vid)
    return {"kept": r.kept, "dropped": r.dropped}


@app.get("/api/videos/{vid}/file")
def video_file(vid: str):
    v = store.video(vid)
    if not v or not Path(v["path"]).exists():
        raise HTTPException(404)
    return FileResponse(v["path"])


# -- run sheet ----------------------------------------------------------------
@app.get("/api/calls")
def list_calls(limit: int = 200):
    out = store.calls(limit)
    for c in out:
        c["thumb"] = f"/api/calls/{c['id']}/thumb" if c.get("thumb") else None
    return out


@app.get("/api/calls/{cid}/thumb")
def call_thumb(cid: str):
    c = store.call(cid)
    if not c or not c.get("thumb") or not Path(c["thumb"]).exists():
        raise HTTPException(404)
    return FileResponse(c["thumb"], media_type="image/jpeg")


@app.delete("/api/calls/{cid}")
def delete_call(cid: str):
    store.delete_call(cid)
    return {"ok": True}


@app.post("/api/calls/{cid}/to-clip")
def call_to_clip(cid: str):
    """Send a call to the label queue (prediction pre-filled as the proposal)."""
    c = store.call(cid)
    if not c or not c.get("video_id"):
        raise HTTPException(400, "only calls from stored videos can become training clips")
    clip = store.add_clip(c["video_id"], max(0, c["t_start"] - 0.6), c["t_end"] + 0.4,
                          c["components"], origin="prediction")
    return {"id": clip}


# -- label queue ----------------------------------------------------------------
@app.get("/api/clips")
def list_clips(status: str | None = None):
    clips = store.clips(status)
    for c in clips:
        if c.get("components"):
            c["name"] = compose_name(TrickComponents.from_dict(c["components"]))
        c["file"] = f"/api/clips/{c['id']}/file" if clip_path(store, c["id"]).exists() else None
    return clips


@app.get("/api/clips/{cid}/file")
def clip_file(cid: str):
    """The clip cut into its own file by `trickfinder cut-clips`."""
    if not any(c["id"] == cid for c in store.clips()):   # hides clips of blocked videos
        raise HTTPException(404)
    path = clip_path(store, cid)
    if not path.exists():
        raise HTTPException(404, "clip not cut yet: run trickfinder cut-clips")
    return FileResponse(path, media_type="video/mp4")


class ClipCreate(BaseModel):
    video_id: str
    start: float
    end: float
    components: dict
    status: str = "confirmed"


@app.post("/api/clips")
def create_clip(body: ClipCreate):
    """Hand-labelled clip: the user marked the trick's start/end and set its parts."""
    v = store.video(body.video_id)
    if not v:
        raise HTTPException(404, "unknown video")
    if body.status not in ("proposed", "confirmed"):
        raise HTTPException(400, "bad status")
    if not (0 <= body.start < body.end) or body.end - body.start > 30:
        raise HTTPException(400, "clip must have start < end and be at most 30 s long")
    comps = TrickComponents.from_dict(body.components).normalized()
    jumps = None
    try:
        from ..labeling.split import count_jumps
        jumps = len(count_jumps(store, body.video_id, body.start, body.end))
    except Exception:
        pass   # video not cached: can't check, accept as labelled by a person
    cid = store.add_clip(body.video_id, body.start, body.end, comps.to_dict(),
                         origin="manual", status=body.status)
    warning = None
    if jumps is not None and jumps != 1:
        warning = (f"This range has {jumps} jumps by the detector's count. "
                   "Each clip should hold exactly one trick.")
    return {"id": cid, "name": compose_name(comps), "jumps": jumps, "warning": warning}


class ClipUpdate(BaseModel):
    components: dict | None = None
    status: str | None = None
    start: float | None = None
    end: float | None = None


@app.put("/api/clips/{cid}")
def update_clip(cid: str, body: ClipUpdate):
    if body.status and body.status not in ("proposed", "confirmed", "rejected"):
        raise HTTPException(400, "bad status")
    comps = TrickComponents.from_dict(body.components).normalized().to_dict() if body.components else None
    store.update_clip(cid, comps, body.status, body.start, body.end)
    return {"ok": True}


# -- live session -----------------------------------------------------------------
@app.websocket("/ws/session")
async def ws_session(ws: WebSocket):
    """Client sends {"action": "start", "source": {...}}; server streams events.

    Send {"action": "stop"} (or close the socket) to end.
    """
    await ws.accept()
    loop = asyncio.get_running_loop()
    session: Session | None = None
    queue: asyncio.Queue = asyncio.Queue(maxsize=64)

    def worker(sess: Session):
        try:
            for event in sess.run():
                if event["type"] == "frame" and queue.full():
                    continue  # slow client: drop frames, never calls
                asyncio.run_coroutine_threadsafe(queue.put(event), loop).result(timeout=10)
        except TimeoutError:
            sess.stop()  # client went away
        except Exception as exc:  # surface errors to the dashboard
            asyncio.run_coroutine_threadsafe(queue.put({"type": "error", "message": str(exc)}), loop)
            asyncio.run_coroutine_threadsafe(queue.put({"type": "end"}), loop)

    async def pump():
        while True:
            event = await queue.get()
            await ws.send_json(event)
            if event["type"] == "end":
                return

    pump_task = None
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("action") == "start":
                if session:
                    session.stop()
                if pump_task:
                    await pump_task
                session = Session(msg.get("source") or {"kind": "synthetic"}, store)
                threading.Thread(target=worker, args=(session,), daemon=True).start()
                pump_task = asyncio.create_task(pump())
            elif msg.get("action") == "stop" and session:
                session.stop()
            elif msg.get("action") == "select" and session:
                # x, y arrive in display pixels; the session scales to frame pixels.
                sc = getattr(session, "display_scale", 1.0) or 1.0
                session.select(float(msg["x"]) / sc, float(msg["y"]) / sc)
            elif msg.get("action") == "unlock" and session:
                session.unlock()
    except WebSocketDisconnect:
        pass
    finally:
        if session:
            session.stop()
        if pump_task:
            pump_task.cancel()
