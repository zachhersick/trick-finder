"""Train the temporal model, then export it to ONNX for the API.

    trickfinder train --synthetic 20000 --epochs 20            # pretrain
    trickfinder train --synthetic 5000 --real --epochs 30 \\
        --init models/trick_temporal.pt                         # fine-tune

Real clips are oversampled so a few hundred labelled hits are not drowned out
by synthetic data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..features.kinematics import FEATURE_DIM
from ..store import DATA_DIR, MODELS_DIR
from ..taxonomy import HEADS
from .dataset import IGNORE, real_set, synthetic_set
from .temporal import HEAD_NAMES, TrickTransformer
from .window import POST_S, PRE_S, SEQ_LEN

# Spin and grab matter most to the call; weight their losses up.
HEAD_WEIGHT = {"spin": 2.0, "grab": 1.5, "axis": 1.2, "inversions": 1.0,
               "takeoff": 1.0, "landing": 0.5, "direction": 0.3, "is_jump": 2.5}
MODEL_VERSION = 2   # bump when inputs/heads change; older exports are refused at load


def _batches(n, bs, rng, weights=None):
    idx = rng.choice(n, size=n, replace=weights is not None, p=weights)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def evaluate(model, X, Y, device) -> dict:
    model.eval()
    correct = np.zeros(len(HEAD_NAMES)); total = np.zeros(len(HEAD_NAMES)); exact = 0; n_pos = 0
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512]).to(device)
            outs = model(xb)
            yb = Y[i:i + 512]
            preds = np.stack([o.argmax(1).cpu().numpy() for o in outs], 1)
            mask = yb != IGNORE
            correct += ((preds == yb) & mask).sum(0); total += mask.sum(0)
            key = [HEAD_NAMES.index(h) for h in ("takeoff", "axis", "inversions", "spin", "grab")]
            pos = yb[:, -1] == 1
            exact += ((preds[:, key] == yb[:, key]).all(1) & pos).sum()
            n_pos += pos.sum()
    acc = {h: float(correct[i] / max(total[i], 1)) for i, h in enumerate(HEAD_NAMES)}
    acc["exact_call"] = float(exact / max(n_pos, 1))
    return acc


def _split_real(G: np.ndarray, rng, frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Validation split for real windows, by video when there are several
    (so the score means "works on footage it never saw"), else by clip."""
    videos = sorted({g.split(":")[0] for g in G})
    key = (lambda g: g.split(":")[0]) if len(videos) >= 3 else (lambda g: g)
    groups = sorted({key(g) for g in G})
    rng.shuffle(groups)
    n_val = max(1, int(round(frac * len(groups)))) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    is_val = np.array([key(g) in val_groups for g in G], bool)
    return np.where(~is_val)[0], np.where(is_val)[0]


def calibrate(model, X: np.ndarray, Y: np.ndarray, device, target_acc: float = 0.8) -> dict:
    """Pick the confidence below which calls read "Jump, trick unclear":
    the lowest threshold where kept calls are right >= target_acc of the time."""
    from ..inference.model_predictor import joint_decode
    from ..taxonomy import HEADS

    pos = Y[:, -1] == 1
    X, Y = X[pos], Y[pos]
    if len(X) < 5:
        return {"unsure_below": None, "n": int(len(X))}
    model.eval()
    confs, ok = [], []
    names = list(HEADS)
    with torch.no_grad():
        outs = model(torch.from_numpy(X).to(device))
    P = [torch.softmax(o, 1).cpu().numpy() for o in outs]
    for r in range(len(X)):
        probs = {h: P[i][r] for i, h in enumerate(HEAD_NAMES)}
        best, p_combo = joint_decode(probs)
        grab_i = int(probs["grab"].argmax())
        conf = float(np.sqrt(p_combo * probs["grab"].max()) * np.sqrt(probs["is_jump"][1]))
        truth = {h: HEADS[h][Y[r, names.index(h)]] for h in ("takeoff", "axis", "inversions", "spin")}
        right = all(best[h] == truth[h] for h in truth) and grab_i == Y[r, names.index("grab")]
        confs.append(conf); ok.append(right)
    confs, ok = np.array(confs), np.array(ok)
    chosen = 0.95
    for t in np.arange(0.3, 0.96, 0.05):
        keep = confs >= t
        if keep.sum() >= 3 and ok[keep].mean() >= target_acc:
            chosen = float(round(t, 2))
            break
    keep = confs >= chosen
    return {"unsure_below": chosen, "n": int(len(X)), "kept": float(keep.mean()),
            "acc_kept": float(ok[keep].mean()) if keep.any() else None, "acc_all": float(ok.mean())}


def train(synthetic: int = 20000, real: bool = False, epochs: int = 20, batch: int = 128,
          lr: float = 3e-4, init: str | None = None, out_dir: Path = MODELS_DIR,
          data_dir: Path = DATA_DIR, workers: int = 4, seed: int = 0, device: str | None = None,
          neg_frac: float = 0.35) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    t0 = time.time()
    Xs, Ys = (synthetic_set(synthetic, seed0=seed * 1_000_000, workers=workers, neg_frac=neg_frac)
              if synthetic else (np.zeros((0, SEQ_LEN, FEATURE_DIM), np.float32), np.zeros((0, len(HEAD_NAMES)), np.int64)))
    if real:
        Xr, Yr, Gr = real_set(Path(data_dir))
    else:
        Xr, Yr, Gr = np.zeros((0, SEQ_LEN, FEATURE_DIM), np.float32), np.zeros((0, len(HEAD_NAMES)), np.int64), np.array([])
    n_real_pos = int((Yr[:, -1] == 1).sum()) if len(Yr) else 0
    print(f"data: {len(Xs)} synthetic, {len(Xr)} real windows ({n_real_pos} real tricks) ({time.time() - t0:.0f}s)")
    if not len(Xs) and not len(Xr):
        raise SystemExit("no training data: pass --synthetic N and/or --real")

    # Validation: synthetic random 10%; real held out by video (or by clip).
    ps = rng.permutation(len(Xs)); s_val, s_tr = ps[:max(1, len(Xs) // 10)] if len(Xs) else ps, ps[len(Xs) // 10:]
    r_tr, r_val = _split_real(Gr, rng) if len(Xr) else (np.zeros(0, int), np.zeros(0, int))

    # Sampling weights: real windows ~30% of draws; rare real tricks up-weighted.
    w_s = np.ones(len(s_tr))
    w_r = np.ones(len(r_tr))
    if len(r_tr):
        from ..taxonomy import HEADS
        key = [tuple(Yr[i, :len(HEADS)]) for i in r_tr]
        counts = {k: key.count(k) for k in set(key)}
        w_r = np.array([1 / np.sqrt(counts[k]) for k in key])
        w_r *= (0.3 * max(len(s_tr), 1) / max(w_r.sum(), 1e-6)) if len(s_tr) else 1.0
    Xtr = np.concatenate([Xs[s_tr], Xr[r_tr]]) if len(r_tr) else Xs[s_tr]
    Ytr = np.concatenate([Ys[s_tr], Yr[r_tr]]) if len(r_tr) else Ys[s_tr]
    wtr = np.concatenate([w_s, w_r]) if len(r_tr) else w_s
    wtr = wtr / wtr.sum()
    real_val_ok = len(r_val) and (Yr[r_val, -1] == 1).sum() >= 10

    model = TrickTransformer().to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps = epochs * (len(Xtr) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=0.05)

    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        losses = []
        for bi in _batches(len(Xtr), batch, rng, wtr):
            xb = torch.from_numpy(Xtr[bi]).to(device)
            xb = xb + 0.01 * torch.randn_like(xb)  # feature jitter
            yb = torch.from_numpy(Ytr[bi]).to(device)
            outs = model(xb)
            loss = sum(HEAD_WEIGHT[h] * ce(o, yb[:, i])
                       for i, (h, o) in enumerate(zip(HEAD_NAMES, outs))
                       if (yb[:, i] != IGNORE).any())   # all-ignored head -> CE would be NaN
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        line = f"epoch {ep + 1:>2}/{epochs}  loss {np.mean(losses):.3f}"
        acc_s = evaluate(model, Xs[s_val], Ys[s_val], device) if len(s_val) else None
        acc_r = evaluate(model, Xr[r_val], Yr[r_val], device) if len(r_val) else None
        if acc_s:
            line += "  synthetic: " + " ".join(f"{k} {v:.2f}" for k, v in acc_s.items() if k in ("spin", "grab", "is_jump", "exact_call"))
        if acc_r:
            line += "  | REAL held-out: " + " ".join(f"{k} {v:.2f}" for k, v in acc_r.items() if k in ("spin", "axis", "grab", "is_jump", "exact_call"))
        print(line, flush=True)
        ref = acc_r if real_val_ok else acc_s
        score = ref["exact_call"] + ref["is_jump"]
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "trick_temporal.pt")
    final_s = evaluate(model, Xs[s_val], Ys[s_val], device) if len(s_val) else None
    final_r = evaluate(model, Xr[r_val], Yr[r_val], device) if len(r_val) else None
    calib = calibrate(model, Xr[r_val], Yr[r_val], device) if real_val_ok else \
        calibrate(model, Xs[s_val], Ys[s_val], device)
    calib["on"] = "real held-out clips" if real_val_ok else "synthetic validation"
    export_onnx(model.cpu(), out_dir / "trick_temporal.onnx")
    meta = {
        "version": MODEL_VERSION,
        "heads": {h: list(v) for h, v in HEADS.items()}, "head_order": HEAD_NAMES,
        "seq_len": SEQ_LEN, "feature_dim": FEATURE_DIM, "pre_s": PRE_S, "post_s": POST_S,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"), "synthetic": synthetic,
        "real": int(len(Xr)), "real_tricks": n_real_pos,
        "val_accuracy": final_s, "real_val_accuracy": final_r,
        "unsure_below": calib.get("unsure_below"), "calibration": calib,
    }
    (out_dir / "trick_temporal.json").write_text(json.dumps(meta, indent=2))
    print("saved", out_dir / "trick_temporal.onnx")
    print("synthetic val:", json.dumps(final_s))
    print("REAL held-out:", json.dumps(final_r))
    print("calibration:", json.dumps(calib))
    return meta


def export_onnx(model: nn.Module, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, SEQ_LEN, FEATURE_DIM)
    torch.onnx.export(model, dummy, str(path), input_names=["features"], output_names=HEAD_NAMES,
                      dynamic_axes={"features": {0: "batch"}}, opset_version=17, dynamo=False)
