"""Collect Creative Commons footage from YouTube, and nothing else.

Every candidate's license metadata is checked before download. Anything not
marked "Creative Commons Attribution" is skipped and logged. Attribution
(title, uploader, URL, license) is stored with each video and written to
data/ATTRIBUTION.md, which CC BY requires whenever the footage is reused.

    trickfinder ingest-cc --query "freeski park lap" --max 20 --dry-run
    trickfinder ingest-cc --url https://www.youtube.com/watch?v=...
"""

from __future__ import annotations

import shutil
import urllib.parse
from pathlib import Path

from ..store import Store

# YouTube search filter parameter for "Creative Commons" results.
CC_SEARCH_PARAM = "EgIwAQ%3D%3D"


def is_cc_by(info: dict) -> bool:
    lic = (info.get("license") or "").lower()
    return "creative commons" in lic


def search_urls(query: str, max_results: int) -> list[str]:
    import yt_dlp

    url = ("https://www.youtube.com/results?search_query="
           f"{urllib.parse.quote_plus(query)}&sp={CC_SEARCH_PARAM}")
    opts = {"quiet": True, "extract_flat": True, "playlistend": max_results, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        res = ydl.extract_info(url, download=False)
    entries = (res or {}).get("entries") or []
    out = []
    for e in entries:
        vid = e.get("id")
        if vid and len(vid) == 11:
            out.append(f"https://www.youtube.com/watch?v={vid}")
    return out[:max_results]


def attribution_line(info: dict) -> str:
    return (f"\"{info.get('title', '')}\" by {info.get('uploader', 'unknown')} "
            f"({info.get('webpage_url', '')}), {info.get('license', '')}")


def write_attribution(store: Store) -> Path:
    lines = ["# Footage attribution", "",
             "Videos below were collected under Creative Commons licenses. Keep this file with any",
             "footage, clips or derived datasets you share.", ""]
    for v in store.videos():
        if v.get("source_url"):
            lines.append(f"- {v['attribution']}")
    path = store.dir / "ATTRIBUTION.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def ingest(urls: list[str], store: Store, dry_run: bool = False, max_height: int = 720) -> dict:
    import yt_dlp

    report = {"accepted": [], "skipped": []}
    known = {v.get("source_url") for v in store.videos()}
    merge = shutil.which("ffmpeg") is not None
    # Pose only needs pixels, and trick calls come from subtitles, so without
    # ffmpeg (needed to merge audio) take the H.264 video-only stream.
    fmt = (f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/b[height<={max_height}]"
           if merge else
           f"b[height<={max_height}][ext=mp4]/bv*[height<={max_height}][vcodec^=avc1]/bv*[height<={max_height}][ext=mp4]")
    out_dir = store.dir / "videos"
    for url in urls:
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as exc:  # unavailable, private, region locked...
                report["skipped"].append({"url": url, "reason": f"unavailable: {exc}"[:200]})
                continue
        page = info.get("webpage_url", url)
        if not is_cc_by(info):
            report["skipped"].append({"url": page, "reason": f"license is {info.get('license') or 'standard YouTube'}"})
            continue
        if page in known:
            report["skipped"].append({"url": page, "reason": "already ingested"})
            continue
        entry = {"url": page, "title": info.get("title"), "license": info.get("license"),
                 "uploader": info.get("uploader"), "duration": info.get("duration")}
        if dry_run:
            report["accepted"].append(entry)
            continue
        opts = {
            "quiet": True, "format": fmt, "outtmpl": str(out_dir / "yt_%(id)s.%(ext)s"),
            "writeautomaticsub": True, "writesubtitles": True, "subtitleslangs": ["en", "en-US", "en-GB"],
            "subtitlesformat": "vtt",
        }
        if merge:
            opts["merge_output_format"] = "mp4"
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                full = ydl.extract_info(page, download=True)
                path = Path(ydl.prepare_filename(full))
        except Exception as exc:
            report["skipped"].append({"url": page, "reason": f"download failed: {exc}"[:200]})
            continue
        if merge and path.suffix != ".mp4" and path.with_suffix(".mp4").exists():
            path = path.with_suffix(".mp4")
        store.add_video(str(path), title=full.get("title", ""), source_url=page,
                        author=full.get("uploader", ""), license=full.get("license", ""),
                        attribution=attribution_line(full), fps=full.get("fps") or 0,
                        duration=full.get("duration") or 0, id=f"yt_{full['id']}")
        report["accepted"].append(entry)
    if not dry_run:
        write_attribution(store)
    return report
