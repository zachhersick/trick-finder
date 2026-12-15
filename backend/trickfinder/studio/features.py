"""Validation and feature engineering.

validate  - permission, manifest, labels, files, duplicates, class balance,
            and (after `features`) that each clip holds exactly one jump.
features  - per clip:
    1. poses: video -> per-frame detections + Halpe-26 poses + camera motion
       (inference/frames.FrameProcessor), or a pre-extracted .npz
    2. the athlete: the person who jumps (inference/scene.athlete_sequence)
    3. the air window (inference/events.segment_offline; middle of the clip
       if none is found, flagged)
    4. two feature sets:
       - `window`  [64, F]: the sequence the temporal model reads
         (models/window.make_window, identical to live inference)
       - `summary` [S]: named, engineered features for classical models and
         for inspecting the data (SUMMARY_FEATURES below)
Outputs go to work/: poses/<clip>.npz, features.npz, summary.csv.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..features.camera import IDENTITY, accumulate
from ..features.kinematics import body_signals
from ..inference.events import segment_offline
from ..inference.heuristics import count_inversions, expand_window, facing_vs_travel, measure_spin
from ..models.window import make_window
from ..phases import air_evidence
from ..taxonomy import HEADS
from .manifest import ClipRow, load_manifest
from .project import Project, require_permission

SUMMARY_FEATURES = [
    "air_s", "spin_deg", "spin_deg_plus_inv", "inversions", "torso_turn_deg", "max_tilt_deg",
    "yaw_rate_max", "yaw_rate_mean", "ballistic_mean", "ballistic_max", "accel_ratio_med",
    "reliable_frac", "skier_px", "hand_foot_min", "touch_frac", "touch_both_frac",
    "touch_same_frac", "touch_cross_frac", "grab_along_mean", "takeoff_switch",
    "inverted_frac", "found_air",
]


# -- validation ------------------------------------------------------------------
def validate(project: Project, check_jumps: bool = True) -> dict:
    require_permission(project, "validate")
    rows = load_manifest(project)
    report = {"clips": len(rows), "errors": [], "warnings": [], "classes": {}, "videos": {}}
    hashes: dict[str, str] = {}
    for r in rows:
        report["errors"] += r.problems
        if not r.path.exists():
            report["errors"].append(f"{r.path}: file not found")
            continue
        h = hashlib.sha256(r.path.read_bytes()).hexdigest()
        if h in hashes:
            report["warnings"].append(f"{r.path.name}: identical to {hashes[h]} (duplicate clip)")
        hashes[h] = r.path.name
    labels = Counter(r.label for r in rows if not r.problems)
    report["classes"] = dict(labels.most_common())
    report["videos"] = dict(Counter(r.video for r in rows))
    for name, n in labels.items():
        if n < 3:
            report["warnings"].append(f"only {n} clip(s) of {name!r}: too few to learn or validate it")
    if len(report["videos"]) < 3:
        report["warnings"].append("fewer than 3 source videos: validation can't be held out by video")
    if check_jumps and (project.work / "features.npz").exists():
        meta = json.loads((project.work / "features_meta.json").read_text())
        for cid, info in meta["clips"].items():
            if info["jumps"] != 1 and info["is_jump"]:
                report["warnings"].append(f"{info['file']}: detector sees {info['jumps']} jumps (labelled one trick)")
            if info["jumps"] >= 2:
                report["errors"].append(f"{info['file']}: {info['jumps']} jumps in one clip: split it so each clip is one trick")
    return report


# -- poses -------------------------------------------------------------------------
def _poses_from_video(path: Path, cfg: dict):
    import cv2

    from ..inference.frames import FrameObs, FrameProcessor

    cap = cv2.VideoCapture(str(path))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps_src / cfg["analysis_max_fps"])))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    proc = FrameProcessor(cfg["pose_mode"], device=cfg["device"])
    obs: list[FrameObs] = []
    i = 0
    while True:
        if not cap.grab():
            break
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            obs.append(proc(frame))
        i += 1
    cap.release()
    return obs, fps_src / stride, w, h


def _athlete(obs, fps, w, h):
    from ..inference.scene import athlete_sequence

    seq = athlete_sequence(obs, fps, w, h, 0, len(obs), warmup_s=0.0)
    if seq is None:
        return None
    kp, steps, _ = seq
    return kp, steps


# -- engineered features -------------------------------------------------------------
def summary_features(kp: np.ndarray, fps: float, steps: np.ndarray, air: tuple[int, int], found: bool) -> np.ndarray:
    cam = accumulate(steps)
    sig = body_signals(kp, fps, cam)
    a, b = expand_window(sig, *air, fps)
    a, b = max(a, air[0] - int(0.3 * fps)), min(b, air[1] + int(0.3 * fps))
    spin = measure_spin(sig, a, b)
    inv = count_inversions(sig, a, b)
    ev = air_evidence(kp, fps, cam, sig=sig)
    seg = slice(a, max(b, a + 1))
    yaw_rate = np.abs(np.gradient(sig.yaw)) * fps if len(sig.yaw) > 1 else np.zeros(1)
    tilt = np.degrees(np.arccos(np.clip(-sig.up[seg, 1], -1, 1)))
    hf = sig.hand_foot[seg]
    touch = hf < 0.15
    # where along the foot (heel->toe) the touching hand is, averaged
    along = []
    for i in range(a, b):
        if not touch[i - a].any():
            continue
        h_, f_ = np.unravel_index(np.argmin(sig.hand_foot[i]), (2, 2))
        hand = ("l", "r")[h_]; foot = ("l", "r")[f_]
        from ..pose.keypoints import K
        d = kp[i, K[f"{foot}_big_toe"], :2] - kp[i, K[f"{foot}_heel"], :2]
        w = kp[i, K[f"{hand}_wrist"], :2] - kp[i, K[f"{foot}_ankle"], :2]
        along.append(float(np.dot(w, d) / max(np.dot(d, d), 1e-6)))
    takeoff, _ = facing_vs_travel(sig, max(0, a - int(0.5 * fps)), a, fps)
    size = np.ptp(kp[seg, :, 1], axis=1) if b > a else np.zeros(1)
    vals = {
        "air_s": (b - a) / fps,
        "spin_deg": spin,
        "spin_deg_plus_inv": spin + (360 * inv if inv and spin > 150 else 0),
        "inversions": inv,
        "torso_turn_deg": abs(float(np.degrees(sig.torso[b - 1] - sig.torso[a]))) if b - a > 1 else 0.0,
        "max_tilt_deg": float(tilt.max()) if tilt.size else 0.0,
        "yaw_rate_max": float(np.degrees(yaw_rate[seg]).max()) if b > a else 0.0,
        "yaw_rate_mean": float(np.degrees(yaw_rate[seg]).mean()) if b > a else 0.0,
        "ballistic_mean": float(ev.score[seg].mean()) if b > a else 0.0,
        "ballistic_max": float(ev.score[seg].max()) if b > a else 0.0,
        "accel_ratio_med": float(np.median(ev.ratio[seg])) if b > a else 0.0,
        "reliable_frac": float(sig.reliable[seg].mean()) if b > a else 0.0,
        "skier_px": float(np.median(size)),
        "hand_foot_min": float(hf.min()) if hf.size else 9.0,
        "touch_frac": float(touch.any(axis=(1, 2)).mean()) if hf.size else 0.0,
        "touch_both_frac": float((touch[:, 0].any(1) & touch[:, 1].any(1)).mean()) if hf.size else 0.0,
        "touch_same_frac": float((touch[:, 0, 0] | touch[:, 1, 1]).mean()) if hf.size else 0.0,
        "touch_cross_frac": float((touch[:, 0, 1] | touch[:, 1, 0]).mean()) if hf.size else 0.0,
        "grab_along_mean": float(np.mean(along)) if along else 0.0,
        "takeoff_switch": 1.0 if takeoff == "switch" else 0.0,
        "inverted_frac": float(sig.inverted[seg].mean()) if b > a else 0.0,
        "found_air": 1.0 if found else 0.0,
    }
    return np.array([vals[k] for k in SUMMARY_FEATURES], np.float32)


def _targets(row: ClipRow, mirrored: bool = False) -> np.ndarray:
    from ..models.dataset import targets
    from ..taxonomy import TrickComponents
    c = row.components
    if c is not None and mirrored:
        d = c.to_dict()
        d["direction"] = {"left": "right", "right": "left"}.get(d["direction"], d["direction"])
        c = TrickComponents.from_dict(d)
    return targets(c, direction_known=bool(c and c.direction != "unknown"))


def build_features(project: Project, force: bool = False, progress=print) -> dict:
    require_permission(project, "features")
    cfg = project.config()
    rows = [r for r in load_manifest(project) if not r.problems and r.path.exists()]
    pose_dir = project.work / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    WM, YM = [], []      # horizontally mirrored copies (augmentation; direction swaps)
    W, Sm, Y, meta = [], [], [], {"clips": {}, "summary_features": SUMMARY_FEATURES, "heads": {h: list(v) for h, v in HEADS.items()}}
    ids = []
    for n, r in enumerate(rows, 1):
        cache = pose_dir / f"{r.clip_id}.npz"
        if cache.exists() and not force:
            z = np.load(cache)
            kp, steps, fps, jumps, air = z["kp"], z["steps"], float(z["fps"]), int(z["jumps"]), tuple(z["air"])
        else:
            if r.kind == "pose":
                z = np.load(r.path)
                kp, fps = z["kp"].astype(np.float32), float(z["fps"])
                steps = z["steps"] if "steps" in z else np.repeat(IDENTITY[None], len(kp), 0)
            else:
                obs, fps, w, h = _poses_from_video(r.path, cfg)
                got = _athlete(obs, fps, w, h)
                if got is None:
                    progress(f"  [{n}/{len(rows)}] {r.path.name}: no skier found, skipped")
                    continue
                kp, steps = got
            wins = segment_offline(kp, fps, steps)
            jumps = len(wins)
            air = max(wins, key=lambda x: x[1] - x[0]) if wins else (int(0.15 * len(kp)), max(int(0.85 * len(kp)), 2))
            np.savez_compressed(cache, kp=kp, steps=steps, fps=fps, jumps=jumps, air=np.array(air))
        found = jumps > 0
        cam = accumulate(steps)
        W.append(make_window(kp, fps, air, cam))
        from ..models.dataset import mirror_cam
        from ..models.window import mirror
        width = float(np.nanmax(kp[:, :, 0]) + np.nanmin(kp[:, :, 0]))   # mirror about the clip's centre
        WM.append(make_window(mirror(kp, width), fps, air, mirror_cam(cam, width)))
        YM.append(_targets(r, mirrored=True))
        Sm.append(summary_features(kp, fps, steps, air, found))
        Y.append(_targets(r))
        ids.append(r.clip_id)
        meta["clips"][r.clip_id] = {"file": str(r.path.relative_to(project.root)) if r.path.is_relative_to(project.root) else str(r.path),
                                   "label": r.label, "video": r.video, "rider": r.rider, "event": r.event,
                                   "is_jump": r.components is not None, "jumps": jumps, "air": [int(air[0]), int(air[1])],
                                   "fps": fps}
        progress(f"  [{n}/{len(rows)}] {r.path.name}: {r.label} · {jumps} jump(s) detected")
    if not ids:
        raise SystemExit("no usable clips (run `trickfinder studio validate`)")
    np.savez_compressed(project.work / "features.npz", ids=np.array(ids), window=np.stack(W),
                        summary=np.stack(Sm), y=np.stack(Y), window_mirror=np.stack(WM), y_mirror=np.stack(YM))
    (project.work / "features_meta.json").write_text(json.dumps(meta, indent=1))
    with open(project.work / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["clip_id", "file", "label", "video"] + SUMMARY_FEATURES)
        for cid, s in zip(ids, Sm):
            m = meta["clips"][cid]
            wr.writerow([cid, m["file"], m["label"], m["video"]] + [round(float(x), 4) for x in s])
    return {"clips": len(ids), "window_shape": list(np.stack(W).shape), "summary_features": len(SUMMARY_FEATURES)}


def load_features(project: Project, with_mirror: bool = False):
    z = np.load(project.work / "features.npz", allow_pickle=False)
    meta = json.loads((project.work / "features_meta.json").read_text())
    out = (z["ids"], z["window"], z["summary"], z["y"], meta)
    return out + (z["window_mirror"], z["y_mirror"]) if with_mirror else out
