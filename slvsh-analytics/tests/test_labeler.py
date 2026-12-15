"""SLVSH labeler: parser, API and clip cutting. Standard library only; no footage.

Run:  python -m pytest slvsh-analytics/tests
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labeler"))
import server  # noqa: E402
import trickparse  # noqa: E402


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("text,expect", [
    ("SW DUB 9", {"takeoff": "switch", "inversions": 2, "spin_degrees": 900, "axis": None}),
    ("HD 5 JAPAN", {"spin_degrees": 540, "axis": None, "grabs": [{"grab": "japan", "hand": None}],
                    "modifiers": [{"modifier": "head down"}]}),
    ("TAIL TAP FLAT 5 MUTE", {"axis": "flat", "inversions": 0, "grabs": [{"grab": "mute", "hand": None}],
                              "modifiers": [{"modifier": "tail tap"}]}),
    ("BIO 9 LEAD LIU KANG", {"axis": "bio", "grabs": [{"grab": "liu kang", "hand": "lead"}]}),
    ("SW CORK 4", {"takeoff": "switch", "axis": "cork", "spin_degrees": 450}),
    ("NB5", {"spin_degrees": 540, "modifiers": [{"modifier": "nose butter"}], "feature_type": None}),
    ("SWERVE, FLAT 5 CRITICAL", {"takeoff": None, "modifiers": [{"modifier": "swerve"}]}),
    ("DUB BACK CROTCH GRAB", {"axis": "backflip", "inversions": 2, "name": "Double Backflip Crotch"}),
    ("R7 BLUNT", {"direction": "right", "spin_degrees": 720}),
    ("GAP", {"definition_status": "raw"}),
])
def test_parser_reads_overlay_shorthand_and_keeps_unknowns_null(text, expect):
    p = trickparse.parse(text)
    for k, v in expect.items():
        assert p[k] == v, (k, p)


def test_parser_reports_words_it_cannot_place():
    assert trickparse.parse("SW FULL")["unplaced"] == ["full"]


# ---------------------------------------------------------------- API
@pytest.fixture
def app(tmp_path):
    vids = tmp_path / "videos"
    vids.mkdir()
    (vids / "game.mp4").write_bytes(bytes(range(256)) * 40)   # not a real video; enough for Range tests
    lab = server.Labeler(tmp_path / "slvsh.db", vids, clips=tmp_path / "clips", manifest=tmp_path / "manifest.csv")
    httpd = server.serve(lab, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, lab, vids
    httpd.shutdown()


def call(base, method, path, body=None, headers=None):
    req = urllib.request.Request(base + path, method=method, headers={"Content-Type": "application/json", **(headers or {})},
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req) as r:
            data = r.read()
            return r.status, (json.loads(data) if r.headers.get("Content-Type") == "application/json" else data), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), e.headers


def trick(text):
    return trickparse.parse(text)


def make_game(base):
    st, g, _ = call(base, "POST", "/api/games", {"video_file": "game.mp4", "title": "A vs B", "skier1": "Skier A",
                                                 "skier2": "Skier B", "fps": 30, "crop_bottom": 0.2})
    assert st == 200, g
    return g["game"]["id"]


def label(base, gid, **kw):
    body = {"game_id": gid, "round": 1, "pos": 1, "seat": 1, "role": "set", "result": "accepted",
            "t_start": 1.0, "t_end": 3.0, **kw}
    body["trick"] = trick(body["trick"]) if isinstance(body.get("trick"), str) else body["trick"]
    return call(base, "POST", "/api/labels", body)


def test_video_is_served_with_ranges_and_never_outside_the_folder(app):
    base, _, vids = app
    st, body, h = call(base, "GET", "/video/game.mp4", headers={"Range": "bytes=100-199"})
    assert st == 206 and len(body) == 100 and h["Content-Range"] == f"bytes 100-199/{256 * 40}"
    assert body == (bytes(range(256)) * 40)[100:200]
    st, _, _ = call(base, "GET", "/video/..%2F..%2Fslvsh.db")
    assert st == 404
    st, page, _ = call(base, "GET", "/")
    assert st == 200 and b"SLVSH labeler" in page


def test_set_match_and_a_failed_line(app):
    base, _, _ = app
    gid = make_game(base)
    # Round 1: A sets a two-trick line and lands it.
    assert label(base, gid, trick="SW DUB 10 JAPAN")[0] == 200
    assert label(base, gid, trick="TAIL TAP FLAT 5 MUTE", pos=2, t_start=4, t_end=6)[0] == 200
    # B lands the first trick (trick copied from the set), fails the second.
    st, g, _ = label(base, gid, trick="Switch Double 1080 Japan", seat=2, role="match", t_start=10, t_end=12)
    assert st == 200 and not g["warnings"]
    st, g, _ = label(base, gid, trick="Tail Tap Flat 540 Mute", pos=2, seat=2, role="match", result="rejected",
                     t_start=13, t_end=15)
    assert st == 200
    rows = {(r["seat"], r["pos"]): r for r in g["rows"]}
    assert rows[(2, 1)]["result"] == "accepted" and rows[(2, 1)]["performed"] == "Switch Double 1080 Japan"
    assert rows[(2, 2)]["result"] == "rejected" and rows[(2, 2)]["performed"] is None   # unknown, not assumed
    assert rows[(2, 2)]["intended"] == "Tail Tap Flat 540 Mute"
    assert g["set_tricks"]["1"] == {"1": "Switch Double 1080 Japan", "2": "Tail Tap Flat 540 Mute"}
    lab = app[1]
    with lab.conn() as c:
        outcomes = {r["role"]: r["outcome"] for r in c.execute("SELECT role, outcome FROM attempts")}
        assert outcomes == {"set": "landed", "match": "failed"}
        assert c.execute("SELECT announced_text FROM sets").fetchone()[0] == "Switch Double 1080 Japan / Tail Tap Flat 540 Mute"
        dub = c.execute("SELECT axis, inversions, spin_degrees FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'").fetchone()
        assert tuple(dub) == (None, 2, 1080)                         # axis not stated stays NULL
    # Duplicate label for the same slot is refused, not silently doubled.
    assert label(base, gid, trick="SW DUB 10 JAPAN")[0] == 409


def test_a_match_that_did_something_else(app):
    base, _, _ = app
    gid = make_game(base)
    label(base, gid, trick="FLAT 5 CRITICAL")
    st, g, _ = label(base, gid, trick="Flat 540 Critical", seat=2, role="match",
                     performed=trick("SWERVE FLAT 5 CRITICAL"), t_start=5, t_end=7)
    r = next(x for x in g["rows"] if x["seat"] == 2)
    assert (r["intended"], r["performed"]) == ("Flat 540 Critical", "Swerve Flat 540 Critical")


def test_review_train_edit_delete_and_export(app):
    base, lab, _ = app
    gid = make_game(base)
    _, g, _ = label(base, gid, trick="SWBIO 9 JAPAN")
    rid = g["id"]
    _, g, _ = label(base, gid, trick="HD 5 JAPAN", round=2, t_start=8, t_end=10)
    hd = g["id"]
    row = {r["id"]: r for r in g["rows"]}
    assert row[rid]["export_reason"] is None
    assert row[hd]["export_reason"] == "has modifiers the taxonomy can't hold"
    for i in (rid, hd):
        st, g, _ = call(base, "PATCH", f"/api/labels/{i}", {"review_status": "reviewed", "training_ok": 1})
        assert st == 200
    # Without clips nothing is exported yet; reasons are reported.
    st, ex, _ = call(base, "POST", "/api/export", {})
    assert st == 200 and ex["written"] == 0 and ex["skipped"] == {"no clip file": 2}
    with lab.conn() as c:
        c.execute("UPDATE attempt_tricks SET clip_file = 'clip.mp4' WHERE id = ?", (rid,))
    st, ex, _ = call(base, "POST", "/api/export", {})
    rows = list(csv.DictReader(open(ex["path"], encoding="utf-8")))
    assert ex["written"] == 1 and rows[0]["trick"] == "Switch Bio 900 Japan" and rows[0]["rider"] == "Skier A"
    # Changing the times makes the old clip stale.
    st, g, _ = call(base, "PATCH", f"/api/labels/{rid}", {"t_end": 3.5})
    assert next(r for r in g["rows"] if r["id"] == rid)["clip_file"] is None
    # Edit by re-saving with the id, then delete everything: no orphans left.
    st, g, _ = label(base, gid, id=hd, trick="HD 5 JAPAN", round=2, t_start=8.5, t_end=10)
    assert st == 200 and len(g["rows"]) == 2
    for r in g["rows"]:
        st, g, _ = call(base, "DELETE", f"/api/labels/{r['id']}")
    with lab.conn() as c:
        assert [c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("sets", "set_tricks", "attempts")] == [0, 0, 0]


def test_events_keep_the_score(app):
    base, _, _ = app
    gid = make_game(base)
    call(base, "POST", "/api/events", {"game_id": gid, "kind": "letter", "seat": 2, "t": 30, "letters_seat1": 0, "letters_seat2": 1})
    st, g, _ = call(base, "POST", "/api/events", {"game_id": gid, "kind": "dogs_life", "seat": 2, "t": 40,
                                                   "letters_seat1": 0, "letters_seat2": 1})
    assert st == 200 and [e["kind"] for e in g["events"]] == ["letter", "dogs_life"]
    assert call(base, "POST", "/api/events", {"game_id": gid, "kind": "bogus"})[0] == 400


def test_bad_input_is_refused(app):
    base, _, _ = app
    gid = make_game(base)
    assert label(base, gid, trick="SW DUB 9", t_start=5, t_end=4)[0] == 400
    assert label(base, gid, trick="SW DUB 9", role="judge")[0] == 400
    assert call(base, "POST", "/api/games", {"video_file": "game.mp4", "skier1": "x", "skier2": "y"})[0] == 409
    assert call(base, "POST", "/api/games", {"video_file": "../x.mp4", "skier1": "x", "skier2": "y"})[0] == 404


FFMPEG = server.Labeler.ffmpeg()


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_cut_makes_cropped_clips(app):
    base, lab, vids = app
    real = vids / "real.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=6",
                    "-pix_fmt", "yuv420p", str(real)], check=True)
    st, g, _ = call(base, "POST", "/api/games", {"video_file": "real.mp4", "title": "cut", "skier1": "A", "skier2": "B",
                                                 "fps": 30, "crop_bottom": 0.25})
    gid = g["game"]["id"]
    _, g, _ = label(base, gid, trick="SWBIO 9 JAPAN", t_start=1.0, t_end=3.0)
    call(base, "PATCH", f"/api/labels/{g['id']}", {"training_ok": 1, "review_status": "reviewed"})
    st, r, _ = call(base, "POST", "/api/cut", {"game_id": gid})
    assert st == 200 and r["cut"] == 1 and not r["errors"]
    clip = Path(next(x for x in r["rows"] if x["id"] == g["id"])["clip_file"])
    assert clip.exists()
    probe = subprocess.run([FFMPEG, "-i", str(clip)], capture_output=True, text=True).stderr
    assert "320x134" in probe or "320x136" in probe               # bottom 25% cropped, even height
    assert "Audio" not in probe


def test_labeler_does_not_import_trickfinder():
    import re
    for p in (ROOT / "labeler").rglob("*.py"):
        assert not re.search(r"^\s*(from|import)\s+trickfinder", p.read_text(encoding="utf-8"), flags=re.M), p
