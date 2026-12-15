"""Register footage you filmed yourself or have permission to use."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2

from ..store import Store, new_id

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def ingest_paths(paths: list[str], store: Store, license: str = "own", author: str = "",
                 copy: bool = True) -> list[str]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS) if p.is_dir() else [p]
    ids = []
    known = {str(Path(v["path"]).resolve()) for v in store.videos(include_blocked=True)}
    known_names = {(v["title"], v.get("license")) for v in store.videos(include_blocked=True)}
    for f in files:
        if str(f.resolve()) in known or (f.stem, license) in known_names:
            continue   # already registered (re-running the notebook is safe)
        vid = new_id()
        dest = store.dir / "videos" / f"{vid}{f.suffix.lower()}" if copy else f
        if copy:
            shutil.copy2(f, dest)
        cap = cv2.VideoCapture(str(dest))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        store.add_video(str(dest), title=f.stem, license=license, author=author,
                        attribution=f"{f.name} ({license}{', ' + author if author else ''})",
                        fps=fps, duration=n / fps if fps else 0, id=vid)
        ids.append(vid)
    return ids
