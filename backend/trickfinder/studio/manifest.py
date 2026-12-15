"""Clips and their correct answers.

Two ways to provide them (both may be combined):

1. `manifest.csv` with columns
     clip, trick, video, rider, event, notes      (+ optional component columns)
   - `trick`: the correct answer as spoken/written: "Switch Dub Cork 10 Japan",
     "Japan 3", "Straight Air", or "no trick" (a negative example: riding, a
     rail, a fall...).
   - Optional columns `takeoff, axis, inversions, spin, direction, grab, landing`
     override what was parsed from `trick` (e.g. direction "left").
   - `video`: source video/episode. Splits keep a video's clips together, so
     validation measures performance on footage the model never saw.
   - Lines starting with `#` are comments.

2. Folders: `clips/<Trick name>/<file>`. The folder name is the answer;
   `video` defaults to the part of the file name before `__` (e.g.
   `ep12__rider_a_03.mp4` -> video `ep12`), else the file name.

Clip files: videos (.mp4/.mov/...) or pre-extracted poses (.npz with `kp`
[T,26,3] and `fps`, optional `steps` [T,2,3]).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..taxonomy import HEADS, TrickComponents, check_label, compose_name, parse_call
from .project import Project

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
POSE_EXTS = {".npz"}
NEGATIVE_WORDS = {"no trick", "none", "no jump", "negative", "riding", "rail", "fall", "crash"}
COMPONENT_COLS = list(HEADS)


@dataclass
class ClipRow:
    clip_id: str
    path: Path
    trick: str                          # as written
    components: TrickComponents | None  # None = not a jump (negative example)
    video: str
    rider: str = ""
    event: str = ""
    notes: str = ""
    problems: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return compose_name(self.components) if self.components else "no trick"

    @property
    def kind(self) -> str:
        return "pose" if self.path.suffix.lower() in POSE_EXTS else "video"


def parse_label(text: str, given: set[str] | frozenset = frozenset()) -> TrickComponents | None | str:
    """Correct answer -> components, None for a negative, or an error string.

    A label the taxonomy can't represent exactly ("nosebutter 540", "double
    1080" with no axis, "cork 450") is an error, not a best guess: training on
    a silently changed label is worse than leaving the clip out. `given` names
    component columns the manifest sets explicitly (they resolve assumptions)."""
    t = text.strip()
    if t.lower() in NEGATIVE_WORDS:
        return None
    if t.lower() in ("straight air", "straight", "air"):
        return TrickComponents().normalized()
    issues = check_label(t, given)
    if issues:
        return f"can't use trick name {t!r}: " + "; ".join(issues)
    comps = parse_call(t)
    return comps if comps is not None else f"can't read trick name {t!r}"


def _apply_overrides(comps: TrickComponents, row: dict) -> tuple[TrickComponents, list[str]]:
    d, problems = comps.to_dict(), []
    for col in COMPONENT_COLS:
        v = (row.get(col) or "").strip()
        if not v:
            continue
        vals = HEADS[col]
        cast = int(v) if isinstance(vals[0], int) and v.lstrip("-").isdigit() else v.lower()
        if cast not in vals:
            problems.append(f"{col}={v!r} is not one of {list(vals)}")
        else:
            d[col] = cast
    return TrickComponents.from_dict(d).normalized(), problems


def _clip_id(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).lower().encode()).hexdigest()[:12]


def load_manifest(project: Project) -> list[ClipRow]:
    rows: list[ClipRow] = []
    mpath = project.root / "manifest.csv"
    if mpath.exists():
        lines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        for i, r in enumerate(csv.DictReader(lines), start=2):
            clip = (r.get("clip") or "").strip()
            if not clip:
                continue
            path = project.path(clip)
            given = {c for c in COMPONENT_COLS if (r.get(c) or "").strip()}
            label = parse_label(r.get("trick") or "", given)
            problems = []
            comps = None
            if isinstance(label, str):
                problems.append(f"line {i}: {label}")
            elif label is not None:
                comps, extra = _apply_overrides(label, r)
                problems += [f"line {i}: {p}" for p in extra]
            rows.append(ClipRow(_clip_id(path), path, (r.get("trick") or "").strip(), comps,
                                (r.get("video") or path.stem).strip(), (r.get("rider") or "").strip(),
                                (r.get("event") or "").strip(), (r.get("notes") or "").strip(), problems))
    clips_dir = project.root / "clips"
    listed = {row.path.resolve() for row in rows}
    if clips_dir.exists():
        for folder in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
            label = parse_label(folder.name)
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in VIDEO_EXTS | POSE_EXTS or f.resolve() in listed:
                    continue
                problems = [f"{folder.name}/: {label}"] if isinstance(label, str) else []
                comps = None if isinstance(label, str) or label is None else label
                video = f.stem.split("__")[0] if "__" in f.stem else f.stem
                rows.append(ClipRow(_clip_id(f), f, folder.name, comps, video, problems=problems))
    return rows
