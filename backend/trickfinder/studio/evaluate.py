"""Evaluation: what a run gets right, where it fails, and how sure it should be.

For a split (val by default; use test only for the final number):
  - per component: accuracy of takeoff, axis, inversions, spin, grab, landing
  - exact trick name accuracy, top-3 name accuracy, spin within one step (±180°)
  - jump vs no-trick accuracy (if the dataset has negatives)
  - confusion matrices (spin, axis, grab, takeoff) and a per-trick table
  - calibration: the "trick unclear" threshold, fitted on **val** (never test)
  - every mistake, with its clip file, so you can look at it
Writes runs/<run>/eval_<split>.json, predictions_<split>.csv and report_<split>.html.
"""

from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict

import numpy as np

from ..inference.model_predictor import combo_table
from ..taxonomy import AXES, HEADS, INVERSIONS, LANDINGS, SPINS, TAKEOFFS, TrickComponents, compose_name
from .features import load_features
from .project import Project, require_permission
from .splits import make_splits
from .trainer import load_run, predict_proba

def decode(P: dict[str, np.ndarray], i: int, k: int = 3):
    """Top-k valid tricks for sample i, with probabilities and a confidence."""
    rows, pen = combo_table()
    lp = {h: np.log(np.maximum(P[h][i], 1e-9)) for h in ("takeoff", "axis", "inversions", "spin", "landing")}
    score = (lp["takeoff"][rows[:, 0]] + lp["axis"][rows[:, 1]] + lp["inversions"][rows[:, 2]]
             + lp["spin"][rows[:, 3]] + lp["landing"][rows[:, 4]] + pen)
    p = np.exp(score - score.max()); p /= p.sum()
    grab_order = np.argsort(-P["grab"][i])
    cands = []
    for r in np.argsort(-score)[:k]:
        t, a, inv, s, l = rows[r]
        for g in grab_order[:2]:
            c = TrickComponents(takeoff=TAKEOFFS[t], axis=AXES[a], inversions=INVERSIONS[inv], spin=SPINS[s],
                                landing=LANDINGS[l], grab=HEADS["grab"][g],
                                direction=HEADS["direction"][int(P["direction"][i].argmax())]).normalized()
            cands.append((float(p[r] * P["grab"][i][g]), c))
    cands.sort(key=lambda x: -x[0])
    best_p = float(p[np.argmax(score)])
    jump = float(P["is_jump"][i][1]) if "is_jump" in P else 1.0
    conf = float(np.sqrt(best_p * P["grab"][i].max()) * np.sqrt(jump))
    return cands[:k], conf, jump


def _threshold(confs, oks, target):
    confs, oks = np.array(confs), np.array(oks, bool)
    for t in np.arange(0.3, 0.96, 0.05):
        keep = confs >= t
        if keep.sum() >= 3 and oks[keep].mean() >= target:
            return float(round(t, 2))
    return 0.95


def evaluate(project: Project, run_id: str, split: str = "val") -> dict:
    require_permission(project, "evaluate")
    info, model = load_run(project, run_id)
    splits = make_splits(project)
    ids, W, S, Y, meta = load_features(project)
    pos = {str(c): i for i, c in enumerate(ids)}
    names = list(HEADS)

    def run_split(which):
        idx = np.array([pos[c] for c in splits["splits"][which] if c in pos], int)
        P = predict_proba(info, model, W[idx], S[idx]) if len(idx) else {}
        recs = []
        for j, gi in enumerate(idx):
            cid = str(ids[gi]); m = meta["clips"][cid]
            cands, conf, pjump = decode(P, j)
            truth_jump = bool(Y[gi, -1] == 1)
            truth = TrickComponents(**{h: HEADS[h][Y[gi, names.index(h)]] for h in names
                                       if Y[gi, names.index(h)] != -1}).normalized() if truth_jump else None
            pred = cands[0][1]
            recs.append({"clip_id": cid, "file": m["file"], "video": m["video"], "truth": m["label"],
                         "truth_c": truth, "pred": compose_name(pred), "pred_c": pred,
                         "top3": [compose_name(c) for _, c in cands[:3]], "confidence": round(conf, 3),
                         "p_jump": round(pjump, 3), "is_jump": truth_jump})
        return recs

    recs = run_split(split)
    val_recs = recs if split == "val" else run_split("val")
    target = project.config().get("calibration_target_acc", 0.8)
    cal_src = [r for r in val_recs if r["is_jump"]]
    unsure_below = _threshold([r["confidence"] for r in cal_src],
                              [r["pred"] == r["truth"] for r in cal_src], target) if cal_src else 0.95

    jumps = [r for r in recs if r["is_jump"]]
    res = {"run": run_id, "split": split, "clips": len(recs), "tricks": len(jumps),
           "negatives": len(recs) - len(jumps), "unsure_below": unsure_below,
           "calibrated_on": "val", "per_head": {}, "confusion": {}, "per_trick": {}}
    if jumps:
        for h in ("takeoff", "axis", "inversions", "spin", "grab", "landing", "direction"):
            pairs = [(getattr(r["truth_c"], h), getattr(r["pred_c"], h)) for r in jumps
                     if not (h == "direction" and r["truth_c"].direction == "unknown")]
            if pairs:
                res["per_head"][h] = round(float(np.mean([a == b for a, b in pairs])), 3)
        res["exact_name"] = round(float(np.mean([r["pred"] == r["truth"] for r in jumps])), 3)
        res["top3_name"] = round(float(np.mean([r["truth"] in r["top3"] for r in jumps])), 3)
        res["spin_within_180"] = round(float(np.mean([abs(r["pred_c"].spin - r["truth_c"].spin) <= 180 for r in jumps])), 3)
        kept = [r for r in jumps if r["confidence"] >= unsure_below]
        res["named_share"] = round(len(kept) / len(jumps), 3)
        res["named_accuracy"] = round(float(np.mean([r["pred"] == r["truth"] for r in kept])), 3) if kept else None
        for h in ("spin", "axis", "grab", "takeoff"):
            c = Counter((str(getattr(r["truth_c"], h)), str(getattr(r["pred_c"], h))) for r in jumps)
            res["confusion"][h] = {f"{a}->{b}": n for (a, b), n in c.items()}
        by = defaultdict(list)
        for r in jumps:
            by[r["truth"]].append(r["pred"] == r["truth"])
        res["per_trick"] = {k: {"n": len(v), "accuracy": round(float(np.mean(v)), 3)} for k, v in sorted(by.items())}
    if len(recs) - len(jumps):
        res["jump_vs_no_trick"] = round(float(np.mean([(r["p_jump"] >= 0.5) == r["is_jump"] for r in recs])), 3)
    run_dir = project.runs / run_id
    (run_dir / f"eval_{split}.json").write_text(json.dumps(res, indent=1))
    with open(run_dir / f"predictions_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "video", "truth", "prediction", "top3", "confidence", "p_jump", "correct"])
        for r in recs:
            w.writerow([r["file"], r["video"], r["truth"], r["pred"], " | ".join(r["top3"]),
                        r["confidence"], r["p_jump"], r["pred"] == r["truth"] if r["is_jump"] else (r["p_jump"] < 0.5)])
    (run_dir / f"report_{split}.html").write_text(_html(res, recs, info, project), encoding="utf-8")
    return res


def _matrix_html(conf: dict, title: str) -> str:
    pairs = [k.split("->") for k in conf]
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs}, key=lambda x: (len(x), x))
    m = {(a, b): n for (a, b), n in ((k.split("->"), v) for k, v in conf.items())}
    head = "".join(f"<th>{html.escape(l)}</th>" for l in labels)
    body = ""
    for a in labels:
        cells = ""
        for b in labels:
            n = m.get((a, b), 0)
            cls = "hit" if a == b and n else ("miss" if n else "")
            cells += f"<td class='{cls}'>{n or ''}</td>"
        body += f"<tr><th>{html.escape(a)}</th>{cells}</tr>"
    return f"<h3>{title}: truth (rows) vs predicted (columns)</h3><table class='cm'><tr><th></th>{head}</tr>{body}</table>"


def _html(res, recs, info, project) -> str:
    perm = info.get("permission", {})
    rows = "".join(
        f"<tr><td>{html.escape(r['file'])}</td><td>{html.escape(r['truth'])}</td><td>{html.escape(r['pred'])}</td>"
        f"<td>{r['confidence']:.2f}</td><td>{html.escape(' | '.join(r['top3']))}</td></tr>"
        for r in recs if (r["is_jump"] and r["pred"] != r["truth"]))
    heads = "".join(f"<tr><td>{h}</td><td>{v:.0%}</td></tr>" for h, v in res["per_head"].items())
    tricks = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['n']}</td><td>{v['accuracy']:.0%}</td></tr>"
                     for k, v in res["per_trick"].items())
    mats = "".join(_matrix_html(res["confusion"][h], h.title()) for h in res["confusion"])
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    return f"""<!doctype html><meta charset="utf-8"><title>{project.name} · {res['run']} · {res['split']}</title>
<style>body{{font:14px system-ui,sans-serif;max-width:1100px;margin:24px auto;color:#16202a}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #e1e6ea;padding:4px 8px;text-align:left}}
.cm td{{text-align:center;min-width:28px}}.hit{{background:#d9ead3}}.miss{{background:#f8e1dc}}
.kpi{{display:flex;gap:24px;flex-wrap:wrap}}.kpi div{{border:1px solid #e1e6ea;border-radius:8px;padding:10px 14px}}
.kpi b{{display:block;font-size:22px}}small{{color:#66727e}}</style>
<h1>{html.escape(project.name)}: {res['split']} results</h1>
<p><small>run {res['run']} · model {info['model']} · {res['clips']} clips ({res['tricks']} tricks, {res['negatives']} negatives)
· footage: {html.escape(str(perm.get('owner')))} · permission {html.escape(str(perm.get('reference')))}</small></p>
<div class="kpi"><div><b>{pct(res.get('exact_name'))}</b>exact trick name</div><div><b>{pct(res.get('top3_name'))}</b>right answer in top 3</div>
<div><b>{pct(res.get('spin_within_180'))}</b>spin within ±180°</div><div><b>{pct(res.get('named_share'))}</b>named (rest: "trick unclear")</div>
<div><b>{pct(res.get('named_accuracy'))}</b>accuracy when named</div><div><b>{res['unsure_below']}</b>"trick unclear" below (fitted on val)</div></div>
<h2>Per component</h2><table><tr><th>component</th><th>accuracy</th></tr>{heads}</table>
<h2>Per trick</h2><table><tr><th>trick</th><th>clips</th><th>accuracy</th></tr>{tricks}</table>
<h2>Confusion</h2>{mats}
<h2>Mistakes</h2><table><tr><th>clip</th><th>truth</th><th>predicted</th><th>conf.</th><th>top 3</th></tr>{rows}</table>"""

