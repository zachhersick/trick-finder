"""Train / validation / test splits that don't leak.

Clips are grouped (by source video by default; `rider` or `event` also work)
and whole groups go to one split, so validation and test measure performance
on footage the model never saw. Groups are assigned greedily so each split
gets roughly its share of every trick (stratified as far as groups allow).
The split is frozen in work/splits.json: the test set stays the same across
runs, so runs are comparable. Re-split only with --force.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .features import load_features
from .project import Project, require_permission


def make_splits(project: Project, force: bool = False) -> dict:
    require_permission(project, "split")
    path = project.work / "splits.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    cfg = project.config()["split"]
    ids, _, _, _, meta = load_features(project)
    key = cfg.get("group_by", "video")
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in ids:
        groups[meta["clips"][cid].get(key) or cid].append(str(cid))
    rng = np.random.default_rng(cfg.get("seed", 0))
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda g: -len(groups[g]))           # place big groups first
    total = Counter(meta["clips"][c]["label"] for c in ids)
    share = {"test": cfg["test"], "val": cfg["val"], "train": 1 - cfg["test"] - cfg["val"]}
    got = {s: Counter() for s in share}
    size = {s: 0 for s in share}
    out = {s: [] for s in share}
    n_groups = len(names)
    for i, g in enumerate(names):
        labels = Counter(meta["clips"][c]["label"] for c in groups[g])
        # Too few groups for three splits: keep train, then val.
        options = [s for s in share if share[s] > 0] if n_groups >= 3 else ["train", "val"]

        def deficit(s):
            want = share[s] * len(ids) - size[s]
            label_need = sum(max(0, share[s] * total[l] - got[s][l]) for l in labels)
            return (label_need, want)
        s = max(options, key=deficit)
        if i == 0:
            s = "train"
        out[s] += groups[g]
        size[s] += len(groups[g])
        got[s].update(labels)
    res = {"group_by": key, "splits": out,
           "counts": {s: len(v) for s, v in out.items()},
           "groups": {s: sorted({meta["clips"][c].get(key) or c for c in v}) for s, v in out.items()},
           "labels": {s: dict(got[s]) for s in got}}
    path.write_text(json.dumps(res, indent=1))
    return res
