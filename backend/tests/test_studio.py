"""Studio: permission gate and the full pipeline on a synthetic dataset (no real footage)."""
import json
import os
import tempfile

os.environ.setdefault("TRICKFINDER_DATA", tempfile.mkdtemp(prefix="tf-test-"))
os.environ.setdefault("TRICKFINDER_MODELS", tempfile.mkdtemp(prefix="tf-models-"))
os.environ["TRICKFINDER_DATASETS"] = tempfile.mkdtemp(prefix="tf-datasets-")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from trickfinder.studio.project import PermissionError_, init_project, require_permission  # noqa: E402
from trickfinder.synth.skier import generate, generate_negative  # noqa: E402
from trickfinder.taxonomy import parse_call  # noqa: E402

TRICKS = {"Japan 3": "japan three", "720": "seven", "Backflip": "backflip"}


def grant(project, **scope):
    p = json.loads((project.root / "permission.json").read_text())
    p.update(granted=True, owner="Test Owner", granted_by="Test Person", date_granted="2026-12-14",
             reference="test fixture")
    p["scope"].update(scope)
    (project.root / "permission.json").write_text(json.dumps(p))


@pytest.fixture(scope="module")
def project():
    pr = init_project("synthset", source="synthetic test")
    seed = 0
    for v in range(6):                       # 6 source "videos"
        for name, call in TRICKS.items():
            d = pr.root / "clips" / name
            d.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                c = generate(parse_call(call), seed=seed, fps=30); seed += 1
                np.savez(d / f"vid{v}__{k}.npz", kp=c.kp, fps=c.fps, steps=c.steps)
        neg = generate_negative("ride", seed=500 + v, fps=30)
        d = pr.root / "clips" / "no trick"; d.mkdir(exist_ok=True)
        np.savez(d / f"vid{v}__neg.npz", kp=neg.kp, fps=neg.fps, steps=neg.steps)
    return pr


def test_nothing_runs_without_written_permission(project):
    with pytest.raises(PermissionError_) as e:
        require_permission(project, "features")
    assert "granted" in str(e.value)


def test_full_pipeline(project):
    from trickfinder.studio.evaluate import evaluate
    from trickfinder.studio.export import export
    from trickfinder.studio.features import SUMMARY_FEATURES, build_features, validate
    from trickfinder.studio.splits import make_splits
    from trickfinder.studio.trainer import train

    grant(project, training=True, evaluation=True)
    rep = validate(project)
    assert rep["clips"] == 42 and not rep["errors"]
    assert rep["classes"]["Japan 3"] == 12 and rep["classes"]["no trick"] == 6

    out = build_features(project, progress=lambda *_: None)
    assert out["clips"] == 42 and out["window_shape"][1] == 64 and out["summary_features"] == len(SUMMARY_FEATURES)

    sp = make_splits(project)
    groups = {s: set(g) for s, g in sp["groups"].items()}
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"])   # no video leaks
    assert sp["counts"]["test"] > 0 and sp["counts"]["val"] > 0

    cfg = json.loads((project.root / "config.json").read_text())
    cfg["train"].update(epochs=2, synthetic_mix=0, batch=16)
    (project.root / "config.json").write_text(json.dumps(cfg))
    base = train(project, "baseline", log=lambda *_: None)
    tr = train(project, "transformer", log=lambda *_: None)
    for run in (base, tr):
        r = evaluate(project, run, "val")
        assert 0 <= r["exact_name"] <= 1 and 0.3 <= r["unsure_below"] <= 0.95
        assert (project.runs / run / "report_val.html").exists()
    # the baseline should learn something real from the engineered features
    assert evaluate(project, base, "val")["per_head"]["inversions"] >= 0.5

    with pytest.raises(PermissionError_):        # no deployment scope -> can't install into the app
        export(project, tr, install=True)
    res = export(project, tr)
    meta = json.loads((project.runs / tr / "export" / "trick_temporal.json").read_text())
    assert meta["provenance"]["permission"]["owner"] == "Test Owner" and meta["commercial_use"] is False
    from trickfinder.inference.model_predictor import OnnxPredictor
    pred = OnnxPredictor(project.runs / tr / "export" / "trick_temporal.onnx")
    c = generate(parse_call("seven"), seed=999, fps=30)
    assert pred.predict(c.kp, c.fps, (c.air_start, c.air_end), cam=c.cam).name
    assert res["installed"] is False


def test_manifest_rejects_labels_the_taxonomy_cant_represent():
    from trickfinder.studio.manifest import load_manifest
    pr = init_project("labelcheck", source="synthetic test")
    (pr.root / "manifest.csv").write_text(
        "clip,trick,video,axis\n"
        "a.npz,switch bio 900 japan,g1,\n"
        "b.npz,nosebutter 540,g1,\n"
        "c.npz,double 1080,g1,\n"
        "d.npz,double 1080,g1,cork\n", encoding="utf-8")
    rows = {r.path.name: r for r in load_manifest(pr)}
    assert rows["a.npz"].problems == [] and rows["a.npz"].label == "Switch Bio 9 Japan"
    assert rows["b.npz"].problems and "nosebutter" in rows["b.npz"].problems[0]
    assert rows["c.npz"].problems and "axis not stated" in rows["c.npz"].problems[0]
    assert rows["d.npz"].problems == [] and rows["d.npz"].label == "Double Cork 1080"
