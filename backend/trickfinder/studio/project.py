"""A studio dataset project, and the permission gate in front of it.

A project is one folder (default `datasets/<name>/`, git-ignored, separate from
the app's `data/` so the dashboard never lists it):

    datasets/<name>/
      permission.json   written permission from the footage owner (REQUIRED)
      config.json       feature / split / training settings
      manifest.csv      one row per clip: clip path + correct trick (or use clips/<Trick>/...)
      clips/            your annotated clips
      work/             pipeline outputs (poses, features, splits)
      runs/<run id>/    one folder per training run (config, model, metrics, report)

**Nothing runs without permission.** Every stage calls `require_permission`,
which needs `permission.json` with `"granted": true`, who granted it, when,
and a scope that covers the stage (training, evaluation, deployment...).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..store import ROOT

DATASETS_DIR = Path(os.environ.get("TRICKFINDER_DATASETS", ROOT / "datasets"))

PERMISSION_TEMPLATE = {
    "granted": False,
    "owner": "",                       # who owns the footage, e.g. the channel/company
    "granted_by": "",                  # person who granted it (name, role)
    "contact": "",                     # their email/contact
    "date_granted": "",                # YYYY-MM-DD
    "expires": "",                     # YYYY-MM-DD, or "" for no expiry
    "reference": "",                   # e.g. email subject + date, or contract id
    "scope": {
        "training": False,             # train models on the clips
        "evaluation": False,           # measure accuracy on the clips
        "deployment": False,           # ship a model trained on them in the app
        "commercial": False,           # use that model commercially (broadcast clients)
        "redistribution": False,       # share the clips themselves with anyone else
    },
    "attribution": "",                 # credit line they asked for, if any
    "notes": "Fill this in from the owner's written reply, then set granted to true.",
}

DEFAULT_CONFIG = {
    "source": "",                      # e.g. "SLVSH"
    "analysis_max_fps": 30,
    "pose_mode": "balanced",           # lightweight | balanced
    "device": "cpu",                   # cpu | cuda
    "split": {"val": 0.15, "test": 0.15, "group_by": "video", "seed": 0},
    "train": {
        "model": "transformer",        # transformer | baseline
        "epochs": 40, "batch": 64, "lr": 2e-4,
        "synthetic_mix": 5000,         # synthetic windows mixed in (0 = real only)
        "init": "",                    # checkpoint to fine-tune from, e.g. models/trick_temporal.pt
        "augment_mirror": True,
    },
    "calibration_target_acc": 0.8,
}


class PermissionError_(RuntimeError):
    pass


@dataclass
class Project:
    root: Path

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def config(self) -> dict:
        p = self.root / "config.json"
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if p.exists():
            user = json.loads(p.read_text(encoding="utf-8"))
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        return cfg

    def permission(self) -> dict:
        p = self.root / "permission.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def open_project(name_or_path: str) -> Project:
    p = Path(name_or_path)
    root = p if (p.is_absolute() or p.exists()) else DATASETS_DIR / name_or_path
    if not root.exists():
        raise SystemExit(f"no dataset project at {root} (create one with: trickfinder studio init {name_or_path})")
    return Project(root)


def init_project(name: str, source: str = "") -> Project:
    root = DATASETS_DIR / name
    (root / "clips").mkdir(parents=True, exist_ok=True)
    (root / "work").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    if not (root / "permission.json").exists():
        (root / "permission.json").write_text(json.dumps(PERMISSION_TEMPLATE, indent=2), encoding="utf-8")
    if not (root / "config.json").exists():
        cfg = json.loads(json.dumps(DEFAULT_CONFIG)); cfg["source"] = source
        (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not (root / "manifest.csv").exists():
        (root / "manifest.csv").write_text(
            "clip,trick,video,rider,event,notes\n"
            "# clip: path relative to this folder (e.g. clips/ep12_rider_a_01.mp4)\n"
            "# trick: the correct answer as you'd say it, e.g. Switch Dub Cork 10 Japan / Japan 3 / Straight Air / no trick\n"
            "# video: the source video/episode (keeps all clips of one video in the same split)\n",
            encoding="utf-8")
    return Project(root)


# Which permission scope each stage needs.
STAGE_SCOPE = {
    "validate": "training", "features": "training", "split": "training", "train": "training",
    "evaluate": "evaluation", "export": "training", "install": "deployment",
}


def require_permission(project: Project, stage: str) -> dict:
    """Refuse to touch the clips unless written permission covers this stage."""
    perm = project.permission()
    need = STAGE_SCOPE.get(stage, "training")
    problems = []
    if not perm:
        problems.append("permission.json is missing")
    else:
        if perm.get("granted") is not True:
            problems.append('"granted" is not true')
        for field in ("owner", "granted_by", "date_granted", "reference"):
            if not str(perm.get(field, "")).strip():
                problems.append(f'"{field}" is empty')
        if not perm.get("scope", {}).get(need):
            problems.append(f'scope "{need}" is not granted (needed for {stage})')
        exp = str(perm.get("expires", "")).strip()
        if exp:
            try:
                if date.fromisoformat(exp) < date.today():
                    problems.append(f"permission expired on {exp}")
            except ValueError:
                problems.append(f'"expires" is not a YYYY-MM-DD date: {exp!r}')
    if problems:
        raise PermissionError_(
            f"{project.name}: no permission to run '{stage}' on this footage:\n  - " + "\n  - ".join(problems)
            + f"\nFill in {project.root / 'permission.json'} from the owner's written reply.")
    return perm


def permission_summary(perm: dict) -> dict:
    """What travels with every model trained on the data (model meta, reports)."""
    return {k: perm.get(k) for k in ("owner", "granted_by", "date_granted", "expires", "reference", "scope", "attribution")}
