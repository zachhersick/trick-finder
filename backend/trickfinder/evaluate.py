"""Event-level evaluation on real footage.

    trickfinder eval-video                 # all videos in data/eval/events.json

Replays cached observations (`trickfinder cache-video`) through the same
SceneRunner the live dashboard uses, then scores calls against the ground
truth: false calls per minute of non-trick footage, jump recall, how often a
jump gets exactly one call, and exact-name accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

from .inference.frames import cache_path, load_cache
from .inference.registry import load_predictor
from .inference.scene import SceneRunner
from .store import DATA_DIR

MATCH_PAD_S = 0.5


def replay(video_id: str, data_dir: Path = DATA_DIR, predictor=None) -> dict:
    fps, w, h, t, obs = load_cache(cache_path(data_dir, video_id))
    runner = SceneRunner(fps, w, h, predictor=predictor or load_predictor())
    calls, rejected = [], []
    def collect(events):
        for e in events:
            if e["type"] in ("call", "no_trick"):
                a, b = e["air"]
                rec = {"t0": float(t[min(a, len(t) - 1)]), "t1": float(t[min(b, len(t) - 1)]),
                       "name": e.get("name"), "guess": e.get("guess"), "certain": e.get("certain", True),
                       "confidence": e.get("confidence"),
                       "jump_prob": e.get("jump_prob")}
                (calls if e["type"] == "call" else rejected).append(rec)
    for o in obs:
        collect(runner.push(o)[0])
    collect(runner.flush())
    return {"duration": float(t[-1]) if len(t) else 0.0, "calls": calls, "rejected": rejected}


def _overlap(a0, a1, b0, b1, pad=0.0):
    return min(a1, b1 + pad) - max(a0, b0 - pad) > 0


def score(result: dict, gt: dict) -> dict:
    jumps, ignore = gt.get("jumps", []), gt.get("ignore", [])
    req = [j for j in jumps if j.get("trick")]
    hits = {i: [] for i in range(len(jumps))}
    false = []
    for c in result["calls"]:
        matched = [i for i, j in enumerate(jumps) if _overlap(c["t0"], c["t1"], j["t0"], j["t1"], MATCH_PAD_S)]
        if matched:
            for i in matched:
                hits[i].append(c)
        elif not any(_overlap(c["t0"], c["t1"], a, b) for a, b in ignore):
            false.append(c)
    neg_s = result["duration"] - sum(b - a for a, b in ignore) - sum(j["t1"] - j["t0"] for j in jumps)
    req_idx = [i for i, j in enumerate(jumps) if j.get("trick")]
    found = [i for i in req_idx if hits[i]]
    return {
        "minutes": round(result["duration"] / 60, 2),
        "calls": len(result["calls"]),
        "false_calls": len(false),
        "false_per_min": round(len(false) / max(neg_s / 60, 1e-6), 2),
        "jumps": len(req),
        "recall": f"{len(found)}/{len(req)}",
        "one_call": f"{sum(len(hits[i]) == 1 for i in req_idx)}/{len(req)}",
        "name_ok": f"{sum(hits[i][0]['name'] == jumps[i]['trick'] for i in found)}/{len(req)}",
        "unsure": f"{sum(not hits[i][0].get('certain', True) for i in found)}/{len(found)}",
        "wrong_named": f"{sum(hits[i][0].get('certain', True) and hits[i][0]['name'] != jumps[i]['trick'] for i in found)}/{len(found)}",
        "false_examples": [(round(c["t0"], 1), c["name"]) for c in false[:6]],
        "jump_calls": {jumps[i]["trick"] or f"(jump {jumps[i]['t0']})": [c["name"] for c in hits[i]] for i in hits},
    }


def run(video_ids: list[str] | None = None, data_dir: Path = DATA_DIR) -> dict:
    gt = json.loads((Path(data_dir) / "eval" / "events.json").read_text())["videos"]
    vids = video_ids or [v for v in gt if cache_path(data_dir, v).exists()]
    predictor = load_predictor()
    out, tot = {}, {"false": 0, "neg_min": 0.0, "req": 0, "found": 0, "one": 0, "name": 0, "calls": 0}
    for v in vids:
        if not cache_path(data_dir, v).exists():
            print(f"{v}: not cached (trickfinder cache-video --video {v})")
            continue
        s = score(replay(v, data_dir, predictor), gt[v])
        out[v] = s
        print(f"{v:16} {s['minutes']:5.2f} min  calls {s['calls']:3}  false {s['false_calls']:3} "
              f"({s['false_per_min']:5.2f}/min)  recall {s['recall']}  one-call {s['one_call']}  name {s['name_ok']}  "
              f"unsure {s['unsure']}  confidently-wrong {s['wrong_named']}")
        if s["false_examples"]:
            print("    false:", s["false_examples"])
        for k, v2 in s["jump_calls"].items():
            print(f"    {k:22} -> {v2}")
        tot["false"] += s["false_calls"]; tot["calls"] += s["calls"]
        neg = s["false_calls"] / s["false_per_min"] if s["false_per_min"] else 0
        tot["neg_min"] += neg if neg else 0
        for key, f in (("found", "recall"), ("one", "one_call"), ("name", "name_ok")):
            tot[key] += int(s[f].split("/")[0])
        tot["req"] += s["jumps"]
    print(f"TOTAL calls {tot['calls']}  false {tot['false']}  recall {tot['found']}/{tot['req']}  "
          f"one-call {tot['one']}/{tot['req']}  name {tot['name']}/{tot['req']}")
    return out
