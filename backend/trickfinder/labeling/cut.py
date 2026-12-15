"""Cut every labelled clip out of its source video into its own file.

    trickfinder cut-clips            # writes data/clips/<clip id>.mp4 + data/clips/index.csv

Each file is one trick (H.264, no audio), so the dataset can be browsed,
shared (with data/ATTRIBUTION.md) or loaded without the long source videos.
The DB keeps start/end in the source video as the record of where it came from.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

from ..store import Store
from ..taxonomy import TrickComponents, compose_name


def ffmpeg_exe() -> str:
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise SystemExit("needs ffmpeg: install it, or pip install imageio-ffmpeg") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def clip_path(store: Store, clip_id: str) -> Path:
    return store.dir / "clips" / f"{clip_id}.mp4"


def cut_clip(store: Store, clip: dict, overwrite: bool = False) -> Path | None:
    video = store.video(clip["video_id"])
    if not video or not Path(video["path"]).exists():
        return None
    out = clip_path(store, clip["id"])
    if out.exists() and not overwrite:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Re-encode (not stream copy) so cuts land on the exact frame, not the nearest keyframe.
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{clip['start']:.3f}", "-i", video["path"],
           "-t", f"{clip['end'] - clip['start']:.3f}", "-an", "-c:v", "libx264", "-preset", "fast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return out


def cut_all(store: Store, overwrite: bool = False) -> int:
    rows, n = [], 0
    for clip in store.clips():
        if clip["status"] == "rejected":
            continue
        out = cut_clip(store, clip, overwrite)
        if not out:
            continue
        n += 1
        video = store.video(clip["video_id"]) or {}
        comps = clip.get("components")
        rows.append({
            "clip_id": clip["id"], "file": out.name,
            "trick": compose_name(TrickComponents.from_dict(comps)) if comps else "",
            "status": clip["status"], "source_video": clip["video_id"],
            "start_s": round(clip["start"], 3), "end_s": round(clip["end"], 3),
            "note": clip.get("transcript") or "", "attribution": video.get("attribution", ""),
        })
    index = store.dir / "clips" / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["clip_id"])
        w.writeheader()
        w.writerows(rows)
    return n
