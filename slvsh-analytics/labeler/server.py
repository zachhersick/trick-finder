"""SLVSH labeler: slice a game video into tricks and label them, fast.

    python slvsh-analytics/labeler/server.py --videos <folder with game videos>
    -> open http://127.0.0.1:8765

Standard library only (ffmpeg is used for cutting clips if it's on PATH or the
`imageio-ffmpeg` package is installed). Writes into the analytics schema
(../schema.sql) in a local SQLite file. Never imports trickfinder.

Everything it makes lives in slvsh-analytics/local/ (git-ignored): the
database, cut clips and the exported manifest. SLVSH footage is used for a
personal, noncommercial project only and is never committed.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # slvsh-analytics/
LOCAL = ROOT / "local"
STATIC = HERE / "static"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import export_trickfinder  # noqa: E402
import trickparse  # noqa: E402

LABELER_SCHEMA = """
CREATE TABLE IF NOT EXISTS labeler_games (
  game_id     INTEGER PRIMARY KEY REFERENCES games(id),
  video_file  TEXT NOT NULL,          -- file name inside --videos
  crop_bottom REAL NOT NULL DEFAULT 0 -- fraction of the frame height cut off clips (overlay text)
);
"""
COMPONENTS = ("feature_type", "takeoff", "direction", "spin_degrees", "axis", "inversions", "landing")
ROLES = ("set", "match", "revenge", "unknown")
RESULTS = ("accepted", "rejected", "not_attempted", "unknown")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
class Labeler:
    def __init__(self, db_path: Path, videos: Path, clips: Path | None = None, manifest: Path | None = None):
        self.db_path = Path(db_path)
        self.videos = Path(videos).resolve()
        self.clips = Path(clips or LOCAL / "clips")
        self.manifest = Path(manifest or LOCAL / "manifest.csv")
        self.lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            if not c.execute("SELECT 1 FROM sqlite_master WHERE name = 'games'").fetchone():
                c.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            c.executescript(LABELER_SCHEMA)

    def conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    # -- videos and games ----------------------------------------------------
    def video_path(self, name: str) -> Path:
        p = (self.videos / name).resolve()
        if self.videos not in p.parents or not p.is_file():
            raise ApiError(404, f"no video {name!r}")
        return p

    def list_videos(self) -> list[dict]:
        with self.conn() as c:
            games = {r["video_file"]: dict(r) for r in c.execute(
                "SELECT lg.video_file, g.id AS game_id, g.title FROM labeler_games lg JOIN games g ON g.id = lg.game_id")}
        out = []
        if self.videos.is_dir():
            for p in sorted(self.videos.iterdir()):
                if p.suffix.lower() in VIDEO_EXTS:
                    g = games.get(p.name, {})
                    out.append({"file": p.name, "size": p.stat().st_size,
                                "game_id": g.get("game_id"), "title": g.get("title")})
        return out

    @staticmethod
    def _skier(c, name: str) -> int:
        name = name.strip()
        if not name:
            raise ApiError(400, "skier name is empty")
        row = c.execute("SELECT skier_id FROM skier_aliases WHERE alias = ?", (name.lower(),)).fetchone()
        if row:
            return row[0]
        row = c.execute("SELECT id FROM skiers WHERE display_name = ?", (name,)).fetchone()
        sid = row[0] if row else c.execute("INSERT INTO skiers (display_name) VALUES (?)", (name,)).lastrowid
        c.execute("INSERT OR IGNORE INTO skier_aliases (skier_id, alias) VALUES (?, ?)", (sid, name.lower()))
        return sid

    def create_game(self, b: dict) -> dict:
        video = b.get("video_file") or ""
        self.video_path(video)
        yt = (b.get("youtube_id") or "").strip()
        with self.lock, self.conn() as c:
            if c.execute("SELECT 1 FROM labeler_games WHERE video_file = ?", (video,)).fetchone():
                raise ApiError(409, "this video already has a game")
            platform, ext = ("youtube", yt) if yt else ("file", video)
            c.execute("INSERT OR IGNORE INTO source_videos (platform, external_id, url, title, fps) VALUES (?,?,?,?,?)",
                      (platform, ext, f"https://www.youtube.com/watch?v={yt}" if yt else None,
                       b.get("title") or video, b.get("fps")))
            vid = c.execute("SELECT id FROM source_videos WHERE platform = ? AND external_id = ?",
                            (platform, ext)).fetchone()[0]
            ordinal = c.execute("SELECT COUNT(*) FROM games WHERE source_video_id = ?", (vid,)).fetchone()[0] + 1
            gid = c.execute("INSERT INTO games (source_video_id, ordinal, title, season, event_name, review_status)"
                            " VALUES (?,?,?,?,?, 'unreviewed')",
                            (vid, ordinal, b.get("title") or video, b.get("season"), b.get("event_name"))).lastrowid
            for seat, key in ((1, "skier1"), (2, "skier2")):
                c.execute("INSERT INTO game_participants (game_id, skier_id, seat) VALUES (?,?,?)",
                          (gid, self._skier(c, b.get(key) or ""), seat))
            c.execute("INSERT INTO labeler_games (game_id, video_file, crop_bottom) VALUES (?,?,?)",
                      (gid, video, float(b.get("crop_bottom") or 0)))
        return self.game(gid)

    def update_game(self, gid: int, b: dict) -> dict:
        with self.lock, self.conn() as c:
            if "crop_bottom" in b:
                crop = float(b["crop_bottom"])
                if not 0 <= crop < 0.6:
                    raise ApiError(400, "crop_bottom must be between 0 and 0.6")
                c.execute("UPDATE labeler_games SET crop_bottom = ? WHERE game_id = ?", (crop, gid))
            if b.get("title"):
                c.execute("UPDATE games SET title = ? WHERE id = ?", (b["title"], gid))
        return self.game(gid)

    def game(self, gid: int) -> dict:
        with self.conn() as c:
            g = c.execute("""SELECT g.*, lg.video_file, lg.crop_bottom, v.fps, v.external_id, v.platform
                             FROM games g JOIN labeler_games lg ON lg.game_id = g.id
                             JOIN source_videos v ON v.id = g.source_video_id WHERE g.id = ?""", (gid,)).fetchone()
            if not g:
                raise ApiError(404, f"no game {gid}")
            parts = [dict(r) for r in c.execute(
                """SELECT p.seat, p.skier_id, s.display_name AS name FROM game_participants p
                   JOIN skiers s ON s.id = p.skier_id WHERE p.game_id = ? ORDER BY p.seat""", (gid,))]
            seat_of = {p["skier_id"]: p["seat"] for p in parts}
            rows = []
            for r in c.execute(ROWS_SQL, (gid,)):
                d = dict(r)
                d["seat"] = seat_of.get(d["skier_id"])
                d["export_reason"] = self._export_reason(c, d)
                rows.append(d)
            set_tricks: dict[int, dict[int, str]] = {}
            for r in c.execute("""SELECT s.seq, st.pos, t.canonical_name FROM sets s JOIN set_tricks st ON st.set_id = s.id
                                  JOIN tricks t ON t.id = st.trick_id WHERE s.game_id = ?""", (gid,)):
                set_tricks.setdefault(r["seq"], {})[r["pos"]] = r["canonical_name"]
            events = [dict(r) for r in c.execute("SELECT * FROM game_events WHERE game_id = ? ORDER BY seq", (gid,))]
            tricks = [r[0] for r in c.execute("SELECT canonical_name FROM tricks ORDER BY canonical_name")]
        return {"game": dict(g), "participants": parts, "rows": rows, "set_tricks": set_tricks,
                "events": events, "tricks": tricks}

    @staticmethod
    def _export_reason(c, row: dict) -> str | None:
        """Why this row can't go to TrickFinder yet, ignoring the clip (cut later)."""
        tid = row.get("performed_trick_id")
        if tid is None:
            return "performed trick unknown"
        t = c.execute("""SELECT t.*, (SELECT COUNT(*) FROM trick_modifiers m WHERE m.trick_id = t.id) AS n_modifiers,
                                (SELECT COUNT(*) FROM trick_grabs g WHERE g.trick_id = t.id) AS n_grabs,
                                (SELECT COUNT(*) FROM trick_grabs g WHERE g.trick_id = t.id AND g.hand IS NOT NULL) AS n_hands
                         FROM tricks t WHERE t.id = ?""", (tid,)).fetchone()
        return export_trickfinder.skip_reason({**dict(t), "trick_id": tid, "clip_file": "pending"})

    # -- tricks ----------------------------------------------------------------
    @staticmethod
    def _trick(c, t: dict) -> int:
        name = (t.get("name") or "").strip()
        if not name:
            raise ApiError(400, "trick name is empty")
        vals = []
        for k in COMPONENTS:
            v = t.get(k)
            vals.append(None if v in ("", None) else (int(v) if k in ("spin_degrees", "inversions") else v))
        status = t.get("definition_status") or "partial"
        row = c.execute("SELECT id FROM tricks WHERE canonical_name = ?", (name,)).fetchone()
        if row:
            tid = row[0]
            c.execute(f"UPDATE tricks SET {', '.join(k + ' = ?' for k in COMPONENTS)}, definition_status = ?, notes = ?"
                      " WHERE id = ?", (*vals, status, t.get("notes"), tid))
            c.execute("DELETE FROM trick_grabs WHERE trick_id = ?", (tid,))
            c.execute("DELETE FROM trick_modifiers WHERE trick_id = ?", (tid,))
        else:
            tid = c.execute(f"INSERT INTO tricks (canonical_name, {', '.join(COMPONENTS)}, definition_status, notes)"
                            f" VALUES (?, {', '.join('?' * len(COMPONENTS))}, ?, ?)",
                            (name, *vals, status, t.get("notes"))).lastrowid
        for i, g in enumerate(t.get("grabs") or [], start=1):
            if g.get("grab"):
                c.execute("INSERT INTO trick_grabs (trick_id, ord, grab, hand) VALUES (?,?,?,?)",
                          (tid, i, g["grab"], g.get("hand") or None))
        for i, m in enumerate(t.get("modifiers") or [], start=1):
            if m.get("modifier"):
                c.execute("INSERT INTO trick_modifiers (trick_id, ord, modifier, phase) VALUES (?,?,?,?)",
                          (tid, i, m["modifier"], m.get("phase") or None))
        return tid

    # -- labels ----------------------------------------------------------------
    def save_label(self, b: dict) -> dict:
        """One trick of one attempt. Creates the round (set), the line position
        (set_tricks), the attempt and the attempt_trick as needed."""
        gid, seq, pos = int(b["game_id"]), int(b["round"]), int(b.get("pos") or 1)
        role, result = b.get("role") or "match", b.get("result") or "unknown"
        if role not in ROLES or result not in RESULTS or seq < 1 or pos < 1:
            raise ApiError(400, "bad role, result, round or position")
        t0, t1 = b.get("t_start"), b.get("t_end")
        if t0 is None or t1 is None or float(t1) <= float(t0):
            raise ApiError(400, "mark in (I) and out (O) first; out must be after in")
        warnings = []
        with self.lock, self.conn() as c:
            skier = c.execute("SELECT skier_id FROM game_participants WHERE game_id = ? AND seat = ?",
                              (gid, int(b["seat"]))).fetchone()
            if not skier:
                raise ApiError(400, "no skier in that seat")
            skier = skier[0]
            if b.get("id"):                      # editing: remove the old row, then save fresh
                self._delete_attempt_trick(c, int(b["id"]))
            set_row = c.execute("SELECT id FROM sets WHERE game_id = ? AND seq = ?", (gid, seq)).fetchone()
            set_id = set_row[0] if set_row else c.execute(
                "INSERT INTO sets (game_id, seq, source, review_status) VALUES (?, ?, 'manual', 'unreviewed')",
                (gid, seq)).lastrowid
            trick_id = self._trick(c, b["trick"])
            performed_id = self._trick(c, b["performed"]) if b.get("performed") else None
            st = c.execute("SELECT trick_id FROM set_tricks WHERE set_id = ? AND pos = ?", (set_id, pos)).fetchone()
            if role == "set":
                c.execute("INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (?,?,?) "
                          "ON CONFLICT (set_id, pos) DO UPDATE SET trick_id = excluded.trick_id",
                          (set_id, pos, trick_id))
                c.execute("UPDATE sets SET setter_skier_id = ? WHERE id = ?", (skier, set_id))
            elif st is None:
                c.execute("INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (?,?,?)", (set_id, pos, trick_id))
            elif st[0] != trick_id and performed_id is None:
                # The round already says what was set here; read the typed trick as what was performed.
                performed_id = trick_id
                warnings.append("round already has a different set trick at this position; "
                                "kept it as the intended trick and saved yours as performed")
            if performed_id is None and result == "accepted":
                performed_id = trick_id if role == "set" or st is None or st[0] == trick_id else st[0]
            names = [r[0] for r in c.execute("""SELECT t.canonical_name FROM set_tricks st JOIN tricks t ON t.id = st.trick_id
                                                WHERE st.set_id = ? ORDER BY st.pos""", (set_id,))]
            c.execute("UPDATE sets SET announced_text = ? WHERE id = ?", (" / ".join(names), set_id))

            try_no = int(b.get("try_no") or 1)
            att = c.execute("SELECT id FROM attempts WHERE set_id = ? AND skier_id = ? AND role = ? AND try_no = ?",
                            (set_id, skier, role, try_no)).fetchone()
            att_id = att[0] if att else c.execute(
                "INSERT INTO attempts (set_id, skier_id, role, try_no, source, review_status)"
                " VALUES (?,?,?,?, 'manual', 'unreviewed')", (set_id, skier, role, try_no)).lastrowid
            if c.execute("SELECT 1 FROM attempt_tricks WHERE attempt_id = ? AND pos = ?", (att_id, pos)).fetchone():
                raise ApiError(409, f"round {seq}, position {pos} is already labelled for this skier and role; "
                                    "click the row to edit it")
            at_id = c.execute("""INSERT INTO attempt_tricks (attempt_id, pos, performed_trick_id, result, t_start, t_end,
                                   source, review_status, notes) VALUES (?,?,?,?,?,?, 'manual', 'unreviewed', ?)""",
                              (att_id, pos, performed_id, result, float(t0), float(t1), b.get("notes"))).lastrowid
            self._refresh_attempt(c, att_id)
        return {"id": at_id, "warnings": warnings, **self.game(gid)}

    @staticmethod
    def _refresh_attempt(c, att_id: int) -> None:
        a = c.execute("SELECT set_id FROM attempts WHERE id = ?", (att_id,)).fetchone()
        if not a:
            return
        line = c.execute("SELECT COUNT(*) FROM set_tricks WHERE set_id = ?", (a[0],)).fetchone()[0]
        res = [r[0] for r in c.execute("SELECT result FROM attempt_tricks WHERE attempt_id = ?", (att_id,))]
        outcome = "failed" if "rejected" in res else "landed" if res.count("accepted") >= line > 0 else "unknown"
        c.execute("""UPDATE attempts SET outcome = ?,
                       t_start = (SELECT MIN(t_start) FROM attempt_tricks WHERE attempt_id = ?),
                       t_end = (SELECT MAX(t_end) FROM attempt_tricks WHERE attempt_id = ?) WHERE id = ?""",
                  (outcome, att_id, att_id, att_id))

    def _delete_attempt_trick(self, c, at_id: int) -> None:
        row = c.execute("""SELECT at.attempt_id, at.pos, a.set_id FROM attempt_tricks at
                           JOIN attempts a ON a.id = at.attempt_id WHERE at.id = ?""", (at_id,)).fetchone()
        if not row:
            raise ApiError(404, f"no labelled trick {at_id}")
        att_id, pos, set_id = row
        c.execute("DELETE FROM footage_segments WHERE attempt_trick_id = ?", (at_id,))
        c.execute("DELETE FROM attempt_tricks WHERE id = ?", (at_id,))
        if not c.execute("SELECT 1 FROM attempt_tricks WHERE attempt_id = ?", (att_id,)).fetchone():
            c.execute("UPDATE game_events SET attempt_id = NULL WHERE attempt_id = ?", (att_id,))
            c.execute("DELETE FROM attempts WHERE id = ?", (att_id,))
        else:
            self._refresh_attempt(c, att_id)
        used = c.execute("""SELECT 1 FROM attempt_tricks at JOIN attempts a ON a.id = at.attempt_id
                            WHERE a.set_id = ? AND at.pos = ?""", (set_id, pos)).fetchone()
        if not used:
            c.execute("DELETE FROM set_tricks WHERE set_id = ? AND pos = ?", (set_id, pos))
        if not c.execute("SELECT 1 FROM attempts WHERE set_id = ?", (set_id,)).fetchone():
            c.execute("DELETE FROM set_tricks WHERE set_id = ?", (set_id,))
            c.execute("DELETE FROM sets WHERE id = ?", (set_id,))

    def delete_label(self, at_id: int) -> dict:
        with self.lock, self.conn() as c:
            gid = c.execute("""SELECT s.game_id FROM attempt_tricks at JOIN attempts a ON a.id = at.attempt_id
                               JOIN sets s ON s.id = a.set_id WHERE at.id = ?""", (at_id,)).fetchone()
            if not gid:
                raise ApiError(404, f"no labelled trick {at_id}")
            self._delete_attempt_trick(c, at_id)
        return self.game(gid[0])

    def patch_label(self, at_id: int, b: dict) -> dict:
        allowed = {"t_start": float, "t_end": float, "result": str, "review_status": str,
                   "training_ok": int, "notes": str}
        sets, args = [], []
        for k, cast in allowed.items():
            if k in b:
                v = None if b[k] is None else cast(b[k])
                if k == "result" and v not in RESULTS:
                    raise ApiError(400, "bad result")
                if k == "review_status" and v not in ("unreviewed", "needs_review", "reviewed"):
                    raise ApiError(400, "bad review_status")
                sets.append(f"{k} = ?"); args.append(v)
        if not sets:
            raise ApiError(400, "nothing to change")
        with self.lock, self.conn() as c:
            row = c.execute("""SELECT at.attempt_id, s.game_id, at.clip_file FROM attempt_tricks at
                               JOIN attempts a ON a.id = at.attempt_id JOIN sets s ON s.id = a.set_id
                               WHERE at.id = ?""", (at_id,)).fetchone()
            if not row:
                raise ApiError(404, f"no labelled trick {at_id}")
            if ("t_start" in b or "t_end" in b) and row["clip_file"]:
                sets.append("clip_file = NULL")      # times changed: the old clip is stale
            c.execute(f"UPDATE attempt_tricks SET {', '.join(sets)} WHERE id = ?", (*args, at_id))
            self._refresh_attempt(c, row["attempt_id"])
        return self.game(row["game_id"])

    # -- game events -------------------------------------------------------------
    def add_event(self, b: dict) -> dict:
        gid = int(b["game_id"])
        kind = b.get("kind")
        if kind not in ("letter", "letter_removed", "dogs_life", "game_end", "other"):
            raise ApiError(400, "bad event kind")
        with self.lock, self.conn() as c:
            skier = None
            if b.get("seat"):
                r = c.execute("SELECT skier_id FROM game_participants WHERE game_id = ? AND seat = ?",
                              (gid, int(b["seat"]))).fetchone()
                skier = r[0] if r else None
            seq = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM game_events WHERE game_id = ?", (gid,)).fetchone()[0]
            c.execute("""INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2, notes)
                         VALUES (?,?,?,?,?,?,?,?,?)""",
                      (gid, seq, b.get("t"), kind, skier, b.get("attempt_id"),
                       b.get("letters_seat1"), b.get("letters_seat2"), b.get("notes")))
        return self.game(gid)

    def delete_event(self, eid: int) -> dict:
        with self.lock, self.conn() as c:
            r = c.execute("SELECT game_id FROM game_events WHERE id = ?", (eid,)).fetchone()
            if not r:
                raise ApiError(404, f"no event {eid}")
            c.execute("DELETE FROM game_events WHERE id = ?", (eid,))
        return self.game(r[0])

    # -- clips and export --------------------------------------------------------
    @staticmethod
    def ffmpeg() -> str | None:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg  # optional
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def cut(self, b: dict) -> dict:
        exe = self.ffmpeg()
        if not exe:
            raise ApiError(500, "ffmpeg not found: install it or `pip install imageio-ffmpeg`")
        gid = int(b["game_id"])
        with self.conn() as c:
            todo = [dict(r) for r in c.execute(
                """SELECT at.id, at.t_start, at.t_end, t.canonical_name, lg.video_file, lg.crop_bottom
                   FROM attempt_tricks at JOIN attempts a ON a.id = at.attempt_id JOIN sets s ON s.id = a.set_id
                   JOIN labeler_games lg ON lg.game_id = s.game_id LEFT JOIN tricks t ON t.id = at.performed_trick_id
                   WHERE s.game_id = ? AND at.training_ok = 1 AND at.clip_file IS NULL""", (gid,))]
        done, errors = 0, []
        for r in todo:
            src = self.video_path(r["video_file"])
            slug = re.sub(r"[^a-z0-9]+", "_", (r["canonical_name"] or "unknown").lower()).strip("_")
            out = self.clips / f"game{gid}" / f"{r['id']:05d}_{slug}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [exe, "-y", "-loglevel", "error", "-ss", f"{r['t_start']:.3f}", "-i", str(src),
                   "-t", f"{r['t_end'] - r['t_start']:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "18", "-pix_fmt", "yuv420p"]
            if r["crop_bottom"]:
                cmd += ["-vf", f"crop=iw:trunc(ih*{1 - r['crop_bottom']:.4f}/2)*2:0:0"]
            proc = subprocess.run(cmd + [str(out)], capture_output=True, text=True)
            if proc.returncode or not out.exists():
                errors.append(f"#{r['id']}: {proc.stderr.strip()[-300:]}")
                continue
            with self.lock, self.conn() as c:
                c.execute("UPDATE attempt_tricks SET clip_file = ? WHERE id = ?", (str(out), r["id"]))
            done += 1
        return {"cut": done, "errors": errors, "folder": str(self.clips / f"game{gid}"), **self.game(gid)}

    def export(self) -> dict:
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            n, skipped = export_trickfinder.export(c, self.manifest)
        return {"written": n, "skipped": dict(skipped), "path": str(self.manifest)}


ROWS_SQL = """
SELECT at.id, s.seq AS round, at.pos, a.skier_id, sk.display_name AS skier, a.role, a.try_no, a.outcome,
       at.result, at.t_start, at.t_end, at.review_status, at.training_ok, at.clip_file, at.notes,
       at.performed_trick_id, ti.canonical_name AS intended, tp.canonical_name AS performed
FROM attempt_tricks at
JOIN attempts a   ON a.id = at.attempt_id
JOIN sets s       ON s.id = a.set_id
JOIN skiers sk    ON sk.id = a.skier_id
LEFT JOIN set_tricks st ON st.set_id = s.id AND st.pos = at.pos
LEFT JOIN tricks ti ON ti.id = st.trick_id
LEFT JOIN tricks tp ON tp.id = at.performed_trick_id
WHERE s.game_id = ?
ORDER BY at.t_start, s.seq, at.pos
"""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def make_handler(lab: Labeler):
    class Handler(BaseHTTPRequestHandler):
        server_version = "slvsh-labeler"

        def log_message(self, fmt, *args):  # quiet: one line per error only
            if args and str(args[1]).startswith(("4", "5")):
                sys.stderr.write("%s %s\n" % (self.command, fmt % args))

        # -- plumbing --------------------------------------------------------
        def _json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError as e:
                raise ApiError(400, f"bad JSON: {e}")

        def _dispatch(self, method: str):
            path = unquote(urlparse(self.path).path)
            try:
                if method == "GET" and not path.startswith("/api/"):
                    return self._static(path)
                out = self._api(method, path)
                self._json(out)
            except ApiError as e:
                self._json({"error": str(e)}, e.status)
            except (KeyError, ValueError, TypeError) as e:
                self._json({"error": f"bad request: {e}"}, 400)
            except sqlite3.IntegrityError as e:
                self._json({"error": f"database refused it: {e}"}, 409)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_PATCH(self):
            self._dispatch("PATCH")

        def do_DELETE(self):
            self._dispatch("DELETE")

        # -- routes ----------------------------------------------------------
        def _api(self, method: str, path: str):
            m = re.fullmatch(r"/api/([a-z-]+)(?:/(\d+))?", path)
            if not m:
                raise ApiError(404, "no such endpoint")
            what, num = m.group(1), m.group(2)
            num = int(num) if num else None
            if (method, what) == ("GET", "videos"):
                return lab.list_videos()
            if (method, what) == ("POST", "games") and num is None:
                return lab.create_game(self._body())
            if (method, what) == ("GET", "games") and num:
                return lab.game(num)
            if (method, what) == ("PATCH", "games") and num:
                return lab.update_game(num, self._body())
            if (method, what) == ("POST", "parse"):
                return trickparse.parse(self._body().get("text") or "")
            if (method, what) == ("POST", "labels"):
                return lab.save_label(self._body())
            if (method, what) == ("PATCH", "labels") and num:
                return lab.patch_label(num, self._body())
            if (method, what) == ("DELETE", "labels") and num:
                return lab.delete_label(num)
            if (method, what) == ("POST", "events"):
                return lab.add_event(self._body())
            if (method, what) == ("DELETE", "events") and num:
                return lab.delete_event(num)
            if (method, what) == ("POST", "cut"):
                return lab.cut(self._body())
            if (method, what) == ("POST", "export"):
                return lab.export()
            raise ApiError(404, "no such endpoint")

        def _static(self, path: str):
            if path.startswith("/video/"):
                return self._video(lab.video_path(path[len("/video/"):]))
            name = "index.html" if path in ("/", "") else path.lstrip("/")
            p = (STATIC / name).resolve()
            if STATIC not in p.parents or not p.is_file():
                raise ApiError(404, "not found")
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _video(self, p: Path):
            """Serve a video with Range support, so the browser can seek."""
            size = p.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            status = HTTPStatus.OK
            if rng:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if not m or (not m.group(1) and not m.group(2)):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:                                   # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

    return Handler


def serve(lab: Labeler, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(lab))
    httpd.daemon_threads = True
    return httpd


def main() -> None:
    ap = argparse.ArgumentParser(description="SLVSH labeler: slice game videos into tricks and label them.")
    ap.add_argument("--videos", default=str(LOCAL / "videos"), help="folder with game videos (default: local/videos)")
    ap.add_argument("--db", default=str(LOCAL / "slvsh.db"), help="SQLite file (default: local/slvsh.db)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    Path(a.videos).mkdir(parents=True, exist_ok=True)
    lab = Labeler(Path(a.db), Path(a.videos))
    httpd = serve(lab, port=a.port)
    print(f"SLVSH labeler on http://127.0.0.1:{a.port}  (videos: {lab.videos}, db: {lab.db_path})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
