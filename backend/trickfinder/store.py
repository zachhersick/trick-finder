"""SQLite store for videos, labelled clips and the run sheet of calls."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TRICKFINDER_DATA", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("TRICKFINDER_MODELS", ROOT / "models"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
  id TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT, source_url TEXT,
  author TEXT, license TEXT, attribution TEXT, fps REAL, duration REAL,
  added_at REAL
);
CREATE TABLE IF NOT EXISTS clips (
  id TEXT PRIMARY KEY, video_id TEXT NOT NULL, start REAL, end REAL,
  transcript TEXT, components TEXT, status TEXT DEFAULT 'proposed',
  origin TEXT, updated_at REAL
);
CREATE TABLE IF NOT EXISTS calls (
  id TEXT PRIMARY KEY, created_at REAL, source TEXT, video_id TEXT,
  t_start REAL, t_end REAL, name TEXT, confidence REAL, components TEXT,
  probs TEXT, predictor TEXT, thumb TEXT, certain INTEGER DEFAULT 1, guess TEXT
);
"""

MIGRATIONS = [  # columns added after v0.1; ALTER fails harmlessly if present
    "ALTER TABLE calls ADD COLUMN certain INTEGER DEFAULT 1",
    "ALTER TABLE calls ADD COLUMN guess TEXT",
    "ALTER TABLE videos ADD COLUMN sha256 TEXT",
]


def do_not_use(data_dir: Path = DATA_DIR) -> set[str]:
    """Entries of data/do_not_use.txt (one per line, # comments): video ids
    and/or `sha256:<hex>` content fingerprints.

    Footage we have no rights to (e.g. third-party competition broadcasts) is
    listed here and is never cached, analysed, served, cut, labelled or
    trained on. A fingerprint also catches re-uploads and renamed copies,
    which get a new id. The files themselves are left exactly as they are."""
    p = Path(data_dir) / "do_not_use.txt"
    if not p.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()} - {""}


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.dir = Path(data_dir)
        for sub in ("videos", "thumbs", "poses"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.dir / "trickfinder.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for sql in MIGRATIONS:
            try:
                self.db.execute(sql)
            except sqlite3.OperationalError:
                pass
        self.db.commit()
        self._fingerprint_missing()

    def _fingerprint_missing(self) -> None:
        """Content fingerprints for videos added before fingerprints existed."""
        for r in self._all("SELECT id, path FROM videos WHERE sha256 IS NULL"):
            if Path(r["path"]).exists():
                self._exec("UPDATE videos SET sha256=? WHERE id=?", (file_sha256(r["path"]), r["id"]))

    def blocked_ids(self) -> set[str]:
        """Video ids that must not be used: listed directly, or whose file
        content matches a listed fingerprint (re-uploads, renamed copies)."""
        entries = do_not_use(self.dir)
        hashes = {e.split(":", 1)[1] for e in entries if e.startswith("sha256:")}
        ids = {e for e in entries if not e.startswith("sha256:")}
        if hashes:
            ids |= {r["id"] for r in self._all("SELECT id, sha256 FROM videos") if r["sha256"] in hashes}
        return ids

    def is_blocked_file(self, path: str | Path) -> bool:
        entries = do_not_use(self.dir)
        hashes = {e.split(":", 1)[1] for e in entries if e.startswith("sha256:")}
        return bool(hashes) and file_sha256(path) in hashes

    # -- helpers ------------------------------------------------------------
    def _exec(self, sql: str, args=()) -> None:
        with self._lock:
            self.db.execute(sql, args)
            self.db.commit()

    def _all(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            rows = self.db.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("components", "probs"):
                if d.get(k):
                    d[k] = json.loads(d[k])
            out.append(d)
        return out

    # -- videos -------------------------------------------------------------
    def add_video(self, path: str, title: str = "", source_url: str = "", author: str = "",
                  license: str = "own", attribution: str = "", fps: float = 0,
                  duration: float = 0, id: str | None = None) -> str:
        vid = id or new_id()
        digest = file_sha256(path) if Path(path).exists() else None
        self._exec("INSERT OR REPLACE INTO videos (id, path, title, source_url, author, license, attribution,"
                   " fps, duration, added_at, sha256) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (vid, str(path), title, source_url, author, license, attribution,
                    fps, duration, time.time(), digest))
        return vid

    def videos(self, include_blocked: bool = False) -> list[dict]:
        rows = self._all("SELECT * FROM videos ORDER BY added_at DESC")
        if include_blocked:
            return rows
        blocked = self.blocked_ids()
        return [v for v in rows if v["id"] not in blocked]

    def video(self, vid: str, include_blocked: bool = False) -> dict | None:
        if not include_blocked and vid in self.blocked_ids():
            return None
        rows = self._all("SELECT * FROM videos WHERE id=?", (vid,))
        return rows[0] if rows else None

    # -- clips --------------------------------------------------------------
    def add_clip(self, video_id: str, start: float, end: float, components: dict | None,
                 transcript: str = "", origin: str = "manual", status: str = "proposed") -> str:
        cid = new_id()
        self._exec("INSERT INTO clips VALUES (?,?,?,?,?,?,?,?,?)",
                   (cid, video_id, start, end, transcript,
                    json.dumps(components) if components else None, status, origin, time.time()))
        return cid

    def clips(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self._all("SELECT * FROM clips WHERE status=? ORDER BY updated_at DESC", (status,))
        else:
            rows = self._all("SELECT * FROM clips ORDER BY updated_at DESC")
        blocked = self.blocked_ids()
        return [c for c in rows if c["video_id"] not in blocked]

    def update_clip(self, cid: str, components: dict | None = None, status: str | None = None,
                    start: float | None = None, end: float | None = None) -> None:
        sets, args = [], []
        for col, val in (("components", json.dumps(components) if components else None),
                         ("status", status), ("start", start), ("end", end)):
            if val is not None:
                sets.append(f"{col}=?"); args.append(val)
        sets.append("updated_at=?"); args.append(time.time())
        self._exec(f"UPDATE clips SET {', '.join(sets)} WHERE id=?", (*args, cid))

    # -- calls --------------------------------------------------------------
    def add_call(self, call: dict, source: str, video_id: str | None,
                 t_start: float, t_end: float, thumb: str | None) -> str:
        cid = new_id()
        self._exec("INSERT INTO calls (id, created_at, source, video_id, t_start, t_end, name, confidence,"
                   " components, probs, predictor, thumb, certain, guess) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (cid, time.time(), source, video_id, t_start, t_end, call["name"],
                    call["confidence"], json.dumps(call["components"]), json.dumps(call["probs"]),
                    call["predictor"], thumb, int(call.get("certain", True)),
                    call.get("guess", call["name"])))
        return cid

    def calls(self, limit: int = 200) -> list[dict]:
        blocked = self.blocked_ids()
        rows = self._all("SELECT * FROM calls ORDER BY created_at DESC LIMIT ?", (limit + 1000,))
        return [c for c in rows if c["video_id"] not in blocked][:limit]

    def call(self, cid: str) -> dict | None:
        rows = self._all("SELECT * FROM calls WHERE id=?", (cid,))
        if rows and rows[0]["video_id"] in self.blocked_ids():
            return None
        return rows[0] if rows else None

    def delete_call(self, cid: str) -> None:
        """Remove a call and its thumbnail (a frame copied from the video)."""
        rows = self._all("SELECT thumb FROM calls WHERE id=?", (cid,))
        self._exec("DELETE FROM calls WHERE id=?", (cid,))
        thumb = rows[0]["thumb"] if rows else None
        if thumb and Path(thumb).parent == self.dir / "thumbs":
            Path(thumb).unlink(missing_ok=True)
