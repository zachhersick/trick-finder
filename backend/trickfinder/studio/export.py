"""Export a run for the app.

`export` writes runs/<run>/export/trick_temporal.{onnx,json} with the same
meta the app checks (version, taxonomy, feature size), plus:
  - `unsure_below` calibrated on the validation split
  - `provenance`: dataset, footage owner, permission summary and scope
`--install` copies it into the app's models/ folder; this needs the
permission's `deployment` scope. Without `commercial` scope the meta says
`"commercial_use": false` and the app's health check reports it, so a model
trained on non-commercially licensed clips isn't put on air by mistake.

Only transformer runs can be exported (the app runs the temporal model).
"""

from __future__ import annotations

import json
import shutil
import time

from ..store import MODELS_DIR
from .evaluate import evaluate
from .project import Project, permission_summary, require_permission
from .trainer import load_run


def export(project: Project, run_id: str, install: bool = False) -> dict:
    perm = require_permission(project, "export")
    info, model = load_run(project, run_id)
    if info["model"] != "transformer":
        raise SystemExit("only transformer runs can be exported (the baseline is for comparison)")
    from ..features.kinematics import FEATURE_DIM
    from ..models.train import MODEL_VERSION, export_onnx
    from ..models.window import POST_S, PRE_S, SEQ_LEN
    from ..taxonomy import HEADS
    from .trainer import HEAD_NAMES

    val = evaluate(project, run_id, "val")
    out = project.runs / run_id / "export"
    out.mkdir(exist_ok=True)
    export_onnx(model, out / "trick_temporal.onnx")
    scope = perm.get("scope", {})
    meta = {
        "version": MODEL_VERSION, "heads": {h: list(v) for h, v in HEADS.items()}, "head_order": HEAD_NAMES,
        "seq_len": SEQ_LEN, "feature_dim": FEATURE_DIM, "pre_s": PRE_S, "post_s": POST_S,
        "trained_at": info["created"], "exported_at": time.strftime("%Y-%m-%d %H:%M"),
        "unsure_below": val["unsure_below"], "val_metrics": {k: val.get(k) for k in ("exact_name", "top3_name", "named_share", "named_accuracy")},
        "provenance": {"dataset": project.name, "source": info.get("source", ""), "run": run_id,
                       "permission": permission_summary(perm)},
        "commercial_use": bool(scope.get("commercial")),
    }
    (out / "trick_temporal.json").write_text(json.dumps(meta, indent=2))
    if (project.runs / run_id / "model.pt").exists():
        shutil.copy(project.runs / run_id / "model.pt", out / "trick_temporal.pt")
    result = {"exported": str(out), "installed": False, "commercial_use": meta["commercial_use"]}
    if install:
        require_permission(project, "install")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for f in ("trick_temporal.onnx", "trick_temporal.json", "trick_temporal.pt"):
            if (out / f).exists():
                shutil.copy(out / f, MODELS_DIR / f)
        result["installed"] = str(MODELS_DIR)
    return result
