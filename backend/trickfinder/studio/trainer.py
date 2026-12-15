"""Training: two model families over the same features and splits.

- **baseline**: one gradient-boosted tree classifier per trick component, on
  the named engineered features (work/summary.csv). Fast, interpretable,
  a sanity check: if the transformer can't beat it, something is off.
- **transformer**: the app's temporal model (models/temporal.py) on the
  64-frame windows. Can start from a synthetic-pretrained checkpoint
  (`train.init`) and mix in synthetic windows (`train.synthetic_mix`), so a
  few hundred real clips go further. Model selection uses the validation
  split only; the test split is never looked at during training.

Every run gets its own folder runs/<run id>/ with the exact config, the
split, training history and the model, so runs are reproducible and comparable.
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np

from ..taxonomy import HEADS
from .features import SUMMARY_FEATURES, load_features
from .project import Project, permission_summary, require_permission
from .splits import make_splits

HEAD_NAMES = list(HEADS) + ["is_jump"]
IGNORE = -1


def _index(ids, chosen):
    pos = {str(c): i for i, c in enumerate(ids)}
    return np.array([pos[c] for c in chosen if c in pos], int)


def new_run(project: Project, model: str) -> tuple[str, "Path"]:  # noqa: F821
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{model}"
    d = project.runs / run_id
    d.mkdir(parents=True, exist_ok=True)
    return run_id, d


# -- baseline ------------------------------------------------------------------------
class BaselineModel:
    """Per-head HistGradientBoosting on the engineered summary features."""

    def __init__(self):
        self.models: dict[str, object] = {}
        self.classes: dict[str, np.ndarray] = {}

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "BaselineModel":
        from sklearn.ensemble import HistGradientBoostingClassifier

        for i, h in enumerate(HEAD_NAMES):
            m = Y[:, i] != IGNORE
            y = Y[m, i]
            if m.sum() == 0:
                continue
            if len(np.unique(y)) == 1:
                self.models[h] = ("const", int(y[0]))
            else:
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                                     class_weight="balanced", random_state=0)
                clf.fit(X[m], y)
                self.models[h] = ("hgb", clf)
        return self

    def predict_proba(self, X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for h in HEAD_NAMES:
            n = len(HEADS[h]) if h in HEADS else 2
            P = np.full((len(X), n), 1e-3)
            kind = self.models.get(h)
            if kind is None:
                P[:] = 1 / n
            elif kind[0] == "const":
                P[:, kind[1]] = 1.0
            else:
                clf = kind[1]
                P[:, clf.classes_] = clf.predict_proba(X)
            out[h] = P / P.sum(1, keepdims=True)
        return out


# -- transformer -----------------------------------------------------------------------
def _train_transformer(Xtr, Ytr, Xva, Yva, cfg, run_dir, log):
    import torch
    from torch import nn

    from ..models.temporal import TrickTransformer
    from ..models.train import HEAD_WEIGHT, evaluate

    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    t = cfg["train"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = TrickTransformer().to(device)
    if t.get("init"):
        model.load_state_dict(torch.load(t["init"], map_location=device))
        log(f"initialised from {t['init']}")
    if t.get("synthetic_mix", 0) > 0:
        from ..models.dataset import synthetic_set
        Xs, Ys = synthetic_set(int(t["synthetic_mix"]), seed0=777_000, workers=t.get("workers", 2), neg_frac=0.35)
        # real windows are ~half of every batch, however many synthetic ones there are
        w = np.concatenate([np.full(len(Xtr), 0.5 / max(len(Xtr), 1)), np.full(len(Xs), 0.5 / len(Xs))])
        Xtr, Ytr = np.concatenate([Xtr, Xs]), np.concatenate([Ytr, Ys])
    else:
        w = np.full(len(Xtr), 1 / len(Xtr))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.02)
    steps_per = max(1, len(Xtr) // t["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * steps_per + 1, pct_start=0.1)
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=0.05)
    best, best_state, history = -1.0, None, []
    for ep in range(t["epochs"]):
        model.train()
        losses = []
        for _ in range(steps_per):
            bi = rng.choice(len(Xtr), size=min(t["batch"], len(Xtr)), p=w)
            xb = torch.from_numpy(Xtr[bi]).to(device)
            xb = xb + 0.01 * torch.randn_like(xb)
            yb = torch.from_numpy(Ytr[bi]).to(device)
            outs = model(xb)
            loss = sum(HEAD_WEIGHT[h] * ce(o, yb[:, i]) for i, (h, o) in enumerate(zip(HEAD_NAMES, outs))
                       if (yb[:, i] != IGNORE).any())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        acc = evaluate(model, Xva, Yva, device) if len(Xva) else {}
        history.append({"epoch": ep + 1, "loss": float(np.mean(losses)), **acc})
        log(f"epoch {ep + 1:>3}/{t['epochs']}  loss {np.mean(losses):.3f}  "
            + "  ".join(f"{k} {v:.2f}" for k, v in acc.items() if k in ("spin", "axis", "grab", "is_jump", "exact_call")))
        score = acc.get("exact_call", 0) + acc.get("is_jump", 0) if acc else -float(np.mean(losses))
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, run_dir / "model.pt")
    return model.cpu(), history


def transformer_proba(model, X: np.ndarray) -> dict[str, np.ndarray]:
    import torch

    model.eval()
    with torch.no_grad():
        outs = model(torch.from_numpy(X.astype(np.float32)))
    return {h: torch.softmax(o, 1).numpy() for h, o in zip(HEAD_NAMES, outs)}


# -- entry point -------------------------------------------------------------------------
def train(project: Project, model_type: str | None = None, log=print) -> str:
    perm = require_permission(project, "train")
    cfg = project.config()
    model_type = model_type or cfg["train"]["model"]
    splits = make_splits(project)
    ids, W, S, Y, meta, WM, YM = load_features(project, with_mirror=True)
    tr = _index(ids, splits["splits"]["train"])
    va = _index(ids, splits["splits"]["val"])
    run_id, run_dir = new_run(project, model_type)
    log(f"run {run_id}: {len(tr)} train / {len(va)} val clips "
        f"({len(splits['splits']['test'])} test clips held back), model={model_type}")
    if model_type == "baseline":
        model = BaselineModel().fit(S[tr], Y[tr])
        with open(run_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)
        history = []
    elif model_type == "transformer":
        Xtr, Ytr = W[tr], Y[tr]
        if cfg["train"].get("augment_mirror", True):
            Xtr, Ytr = np.concatenate([Xtr, WM[tr]]), np.concatenate([Ytr, YM[tr]])
        model, history = _train_transformer(Xtr, Ytr, W[va], Y[va], cfg, run_dir, log)
    else:
        raise SystemExit(f"unknown model type {model_type!r} (baseline | transformer)")
    (run_dir / "run.json").write_text(json.dumps({
        "run_id": run_id, "model": model_type, "created": time.strftime("%Y-%m-%d %H:%M"),
        "config": cfg, "splits": splits["counts"], "history": history,
        "summary_features": SUMMARY_FEATURES, "permission": permission_summary(perm),
        "dataset": project.name, "source": cfg.get("source", ""),
    }, indent=1))
    log(f"saved {run_dir}")
    return run_id


def load_run(project: Project, run_id: str):
    run_dir = project.runs / run_id
    info = json.loads((run_dir / "run.json").read_text())
    if info["model"] == "baseline":
        with open(run_dir / "model.pkl", "rb") as f:
            return info, pickle.load(f)
    import torch

    from ..models.temporal import TrickTransformer
    m = TrickTransformer()
    m.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return info, m


def predict_proba(info: dict, model, W: np.ndarray, S: np.ndarray) -> dict[str, np.ndarray]:
    return model.predict_proba(S) if info["model"] == "baseline" else transformer_proba(model, W)


def latest_run(project: Project) -> str:
    runs = sorted(p.name for p in project.runs.iterdir() if (p / "run.json").exists()) if project.runs.exists() else []
    if not runs:
        raise SystemExit("no runs yet (trickfinder studio train)")
    return runs[-1]
