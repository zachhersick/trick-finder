"""Command line: `trickfinder <command>` (or `python -m trickfinder`)."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trickfinder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the API (dashboard talks to it)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")

    s = sub.add_parser("ingest-cc", help="collect Creative Commons videos from YouTube")
    s.add_argument("--query", action="append", default=[], help="search terms (repeatable)")
    s.add_argument("--url", action="append", default=[], help="specific video URL (repeatable)")
    s.add_argument("--max", type=int, default=10, help="results per query")
    s.add_argument("--dry-run", action="store_true", help="check licenses only, download nothing")

    s = sub.add_parser("ingest-local", help="register footage you own or have permission to use")
    s.add_argument("paths", nargs="+")
    s.add_argument("--license", default="own")
    s.add_argument("--author", default="")
    s.add_argument("--no-copy", action="store_true", help="register files where they are (no copy into data/)")

    s = sub.add_parser("transcribe", help="speech -> words with timestamps (faster-whisper)")
    s.add_argument("--video", action="append", default=[], help="video id (default: all)")
    s.add_argument("--model", default="small.en", help="whisper model, e.g. small.en, large-v3")
    s.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    s.add_argument("--force", action="store_true", help="ignore subtitles/cached transcripts")

    s = sub.add_parser("autolabel", help="link each spoken trick call to the jump after it (one-trick clips)")
    s.add_argument("--video", action="append", default=[], help="video id (default: all)")
    s.add_argument("--trust-calls", action="store_true", help="queue linked clips as confirmed")
    s.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("cache-video", help="cache detections, poses and camera motion for fast eval/training")
    s.add_argument("--video", action="append", default=[], help="video id (default: all)")
    s.add_argument("--mode", default="lightweight", choices=["lightweight", "balanced"])
    s.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    s.add_argument("--overwrite", action="store_true")

    s = sub.add_parser("eval-video", help="score calls on cached real footage vs data/eval/events.json")
    s.add_argument("--video", action="append", default=[])

    s = sub.add_parser("split-video", help="split analysed videos into one-trick clips (Label queue)")
    s.add_argument("--video", action="append", default=[], help="video id (default: all)")
    s.add_argument("--no-files", action="store_true", help="don't write clip files")

    s = sub.add_parser("check-clips", help="every clip must hold exactly one jump")
    s.add_argument("--fix", action="store_true", help="reject clips with 2+ jumps")

    s = sub.add_parser("cut-clips", help="cut each labelled clip into its own video file")
    s.add_argument("--overwrite", action="store_true")

    s = sub.add_parser("train", help="train the temporal model and export ONNX")
    s.add_argument("--synthetic", type=int, default=20000, help="synthetic clips to generate")
    s.add_argument("--real", action="store_true", help="include confirmed real clips")
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--batch", type=int, default=128)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--init", default=None, help="start from a .pt checkpoint (fine-tuning)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--neg-frac", type=float, default=0.35, help="share of synthetic no-jump windows")
    s.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], help="default: cuda if available")
    s.add_argument("--out", default=None, help="output folder (default: models/; use a scratch folder for test runs)")

    s = sub.add_parser("eval-synthetic", help="score the active predictor on fresh synthetic clips")
    s.add_argument("--n", type=int, default=300)

    st = sub.add_parser("studio", help="permission-gated training on licensed, annotated clips")
    ss = st.add_subparsers(dest="scmd", required=True)
    x = ss.add_parser("init", help="create a dataset project (datasets/<name>/)")
    x.add_argument("name"); x.add_argument("--source", default="", help="who owns the footage, e.g. SLVSH")
    for name, hlp in (("validate", "check permission, labels, files, duplicates, class balance"),
                      ("features", "poses -> athlete -> air window -> model + engineered features"),
                      ("split", "grouped train/val/test split (frozen)")):
        x = ss.add_parser(name, help=hlp); x.add_argument("project")
        if name in ("features", "split"):
            x.add_argument("--force", action="store_true")
    x = ss.add_parser("train", help="train a run"); x.add_argument("project")
    x.add_argument("--model", choices=["transformer", "baseline"], default=None)
    x = ss.add_parser("evaluate", help="metrics + HTML report for a run"); x.add_argument("project")
    x.add_argument("--run", default=None, help="run id (default: latest)")
    x.add_argument("--split", default="val", choices=["val", "test", "train"])
    x = ss.add_parser("export", help="ONNX + meta for the app"); x.add_argument("project")
    x.add_argument("--run", default=None); x.add_argument("--install", action="store_true",
                                                         help="copy into models/ (needs deployment scope)")
    x = ss.add_parser("runs", help="list runs and their validation scores"); x.add_argument("project")

    a = ap.parse_args(argv)

    if a.cmd == "studio":
        return _studio(a)

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("trickfinder.api.main:app", host=a.host, port=a.port)

    elif a.cmd == "ingest-cc":
        from .ingest.cc_youtube import ingest, search_urls
        from .store import Store
        urls = list(a.url)
        for q in a.query:
            urls += search_urls(q, a.max)
        report = ingest(urls, Store(), dry_run=a.dry_run)
        print(json.dumps(report, indent=2))

    elif a.cmd == "ingest-local":
        from .ingest.local import ingest_paths
        from .store import Store
        ids = ingest_paths(a.paths, Store(), license=a.license, author=a.author, copy=not a.no_copy)
        print(f"{len(ids)} new videos registered", ids)

    elif a.cmd == "transcribe":
        from .labeling.autolabel import transcribe
        from .store import Store
        st = Store()
        vids = [st.video(v) for v in a.video] if a.video else st.videos()
        for v in filter(None, vids):
            d = transcribe(v, st, model=a.model, device=a.device, force=a.force)
            print(v["id"], "-", "no transcript" if not d else f"{len(d['words'])} words ({d['source']})")

    elif a.cmd == "autolabel":
        from .inference.frames import cache_ok, cache_path
        from .labeling.autolabel import link_calls
        from .store import Store
        st = Store()
        vids = [st.video(v) for v in a.video] if a.video else st.videos()
        total = 0
        for v in filter(None, vids):
            if not cache_ok(cache_path(st.dir, v["id"])):
                print(v["id"], "- not cached, run cache-video first"); continue
            r = link_calls(v, st, trust=a.trust_calls, dry_run=a.dry_run)
            total += len(r["linked"])
            print(f"{v['id']}: {len(r['linked'])} linked, {len(r['dropped'])} dropped")
            for x in r["linked"]:
                print(f"   + {x['at']:7.1f}s  “{x['call']}” -> {x['trick']}  clip {x['clip']}")
            for x in r["dropped"]:
                print(f"   - {x.get('at', '')!s:>7}  “{x.get('call', '')}”  {x['reason']}")
        print(f"{total} one-trick clips labelled from speech")

    elif a.cmd == "cache-video":
        import time
        from .inference.frames import cache_ok, cache_path, cache_video
        from .store import Store
        st = Store()
        vids = [st.video(v) for v in a.video] if a.video else st.videos()
        for v in filter(None, vids):
            out = cache_path(st.dir, v["id"])
            if cache_ok(out) and not a.overwrite:
                print(v["id"], "cached"); continue
            t0 = time.time()
            cache_video(v["path"], out, a.mode, device=a.device,
                        progress=lambda n, tot: print(f"  {v['id']}: {n}/{tot} frames", flush=True))
            print(v["id"], f"done in {time.time() - t0:.0f}s", flush=True)

    elif a.cmd == "eval-video":
        from .evaluate import run
        run(a.video or None)

    elif a.cmd == "split-video":
        from .inference.frames import cache_ok, cache_path
        from .labeling.split import split_video
        from .store import Store
        st = Store()
        vids = a.video or [v["id"] for v in st.videos() if cache_ok(cache_path(st.dir, v["id"]))]
        for vid in vids:
            r = split_video(st, vid, cut_files=not a.no_files)
            print(f"{vid}: {len(r.kept)} one-trick clips, {len(r.dropped)} dropped")
            for k in r.kept:
                print(f"   kept {k['t0']:7.2f}-{k['t1']:7.2f}  {k['guess']}")
            for d in r.dropped:
                print(f"   drop {d['t0']:7.2f}  {d['reason']}")

    elif a.cmd == "check-clips":
        from .labeling.split import check_clips
        from .store import Store
        for r in check_clips(Store(), fix=a.fix):
            print(r)

    elif a.cmd == "cut-clips":
        from .labeling.cut import cut_all
        from .store import Store
        st = Store()
        print(cut_all(st, a.overwrite), "clips written to", st.dir / "clips")

    elif a.cmd == "train":
        from .models.train import train
        train(synthetic=a.synthetic, real=a.real, epochs=a.epochs, batch=a.batch, lr=a.lr,
              init=a.init, workers=a.workers, neg_frac=a.neg_frac, device=a.device,
              **({"out_dir": a.out} if a.out else {}))

    elif a.cmd == "eval-synthetic":
        # Full event path on synthetic footage: events, one call per jump, gate.
        import collections
        import numpy as np
        from .inference.events import EventAnalyzer
        from .inference.registry import load_predictor
        from .synth.skier import NEGATIVE_KINDS, generate, generate_negative
        from .taxonomy import compose_name
        pred = load_predictor()
        I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)

        def run(clip):
            an = EventAnalyzer(clip.fps, predictor=pred)
            pad = int(1.5 * clip.fps)
            ev = []
            for k, s in zip([clip.kp[0]] * pad + list(clip.kp) + [clip.kp[-1]] * pad,
                            [I] * pad + list(clip.steps) + [I] * pad):
                ev += an.push(k, s)
            return [e for e in ev + an.flush() if e["type"] == "call"]

        per_jump, names, heads = collections.Counter(), 0, collections.Counter()
        for seed in range(10_000_000, 10_000_000 + a.n):
            clip = generate(seed=seed)
            calls = run(clip)
            per_jump[len(calls)] += 1
            if calls:
                c = calls[0]
                names += c["name"] == compose_name(clip.components)
                for h in ("takeoff", "axis", "inversions", "spin", "grab"):
                    heads[h] += c["components"][h] == getattr(clip.components, h)
        false = collections.Counter()
        n_neg = max(5, a.n // (2 * len(NEGATIVE_KINDS)))
        for kind in NEGATIVE_KINDS:
            for seed in range(n_neg):
                false[kind] += len(run(generate_negative(kind, seed=20_000_000 + seed)))
        print(f"predictor: {getattr(pred, 'name', '?')}")
        print(f"jumps: {a.n}  calls per jump {dict(sorted(per_jump.items()))}  exact name {names / a.n:.2f}")
        print("  per head (of called):", {h: round(v / max(1, a.n - per_jump[0]), 2) for h, v in heads.items()})
        print(f"negatives: {n_neg} per kind, false calls {dict(false)}")


def _studio(a) -> None:
    import json as _json

    from .studio.project import PermissionError_, init_project, open_project
    if a.scmd == "init":
        p = init_project(a.name, a.source)
        print(f"created {p.root}\n  1. fill in permission.json from the owner's written reply\n"
              f"  2. put clips in clips/ (folder per trick) and/or list them in manifest.csv\n"
              f"  3. trickfinder studio validate {a.name}")
        return
    p = open_project(a.project)
    try:
        if a.scmd == "validate":
            from .studio.features import validate
            r = validate(p)
            print(f"{r['clips']} clips from {len(r['videos'])} videos")
            for k, v in r["classes"].items():
                print(f"  {v:4}  {k}")
            for w in r["warnings"]:
                print("  warning:", w)
            for e in r["errors"]:
                print("  ERROR:", e)
            print("OK" if not r["errors"] else f"{len(r['errors'])} error(s): fix them before training")
        elif a.scmd == "features":
            from .studio.features import build_features
            print(build_features(p, force=a.force))
        elif a.scmd == "split":
            from .studio.splits import make_splits
            r = make_splits(p, force=a.force)
            print(_json.dumps({"group_by": r["group_by"], "counts": r["counts"], "groups": r["groups"]}, indent=1))
        elif a.scmd == "train":
            from .studio.trainer import train
            train(p, a.model)
        elif a.scmd == "evaluate":
            from .studio.evaluate import evaluate
            from .studio.trainer import latest_run
            run = a.run or latest_run(p)
            if a.split == "test":
                print("note: the test split is for the final number. Tuning on it makes it meaningless.")
            r = evaluate(p, run, a.split)
            keys = ("exact_name", "top3_name", "spin_within_180", "named_share", "named_accuracy", "unsure_below", "jump_vs_no_trick")
            print(_json.dumps({k: r.get(k) for k in keys} | {"per_head": r["per_head"]}, indent=1))
            print("report:", p.runs / run / f"report_{a.split}.html")
        elif a.scmd == "export":
            from .studio.export import export
            from .studio.trainer import latest_run
            print(export(p, a.run or latest_run(p), install=a.install))
        elif a.scmd == "runs":
            for d in sorted(p.runs.iterdir()) if p.runs.exists() else []:
                ev = d / "eval_val.json"
                score = _json.loads(ev.read_text()) if ev.exists() else {}
                print(f"{d.name:32} exact {score.get('exact_name', '-')}  top3 {score.get('top3_name', '-')}")
    except PermissionError_ as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
