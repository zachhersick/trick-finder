"""One-way export: reviewed single tricks -> a TrickFinder studio manifest.csv.

This is the only link between SLVSH Analytics and TrickFinder. Analytics
never imports TrickFinder, and TrickFinder never writes back here.

A row is exported only when a person has approved it for training:
  result = 'accepted', review_status = 'reviewed' and training_ok = 1.
It is then skipped, with a reason, when TrickFinder's current taxonomy can't
hold it (modifiers, more than one grab, a grab hand, a spin that isn't a
multiple of 180, a rail or butter, a name-only definition) or when there is
no clip file to point at. Skipping beats exporting a label the model would
silently misread.

Footage is never copied: `clip` is the path of a clip that already exists in
the licensed dataset folder. Using it still goes through TrickFinder's
permission gate (datasets/<name>/permission.json).

Usage:
  python export_trickfinder.py --db analytics.db --out manifest.csv
  python export_trickfinder.py --sql schema.sql examples/svancer_koivisto.sql --out manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from collections import Counter
from pathlib import Path

COLUMNS = ["clip", "trick", "video", "rider", "event", "notes"]
COMPONENTS = ["feature_type", "takeoff", "direction", "spin_degrees", "axis", "inversions", "landing"]

CANDIDATES = """
SELECT d.attempt_trick_id, d.clip_file, t.id AS trick_id, t.canonical_name, t.definition_status,
       t.feature_type, t.takeoff, t.direction, t.spin_degrees, t.axis, t.inversions, t.landing,
       v.external_id AS video, sk.display_name AS rider, g.title AS event,
       (SELECT COUNT(*) FROM trick_modifiers m WHERE m.trick_id = t.id)                    AS n_modifiers,
       (SELECT COUNT(*) FROM trick_grabs tg WHERE tg.trick_id = t.id)                      AS n_grabs,
       (SELECT COUNT(*) FROM trick_grabs tg WHERE tg.trick_id = t.id AND tg.hand IS NOT NULL) AS n_hands
FROM attempt_trick_detail d
JOIN games g          ON g.id = d.game_id
JOIN source_videos v  ON v.id = g.source_video_id
JOIN skiers sk        ON sk.id = d.skier_id
LEFT JOIN tricks t    ON t.id = d.performed_trick_id
WHERE d.result = 'accepted' AND d.review_status = 'reviewed' AND d.training_ok = 1
ORDER BY g.id, d.t_start
"""


def skip_reason(r: sqlite3.Row) -> str | None:
    if r["trick_id"] is None:
        return "performed trick unknown"
    if r["clip_file"] is None:
        return "no clip file"
    if r["definition_status"] == "raw":
        return "trick is a name only, not decomposed"
    if r["feature_type"] != "jump":
        return "not a jump (rail, butter or unknown feature)"
    if r["n_modifiers"]:
        return "has modifiers the taxonomy can't hold"
    if r["n_grabs"] > 1:
        return "more than one grab"
    if r["n_hands"]:
        return "grab hand the taxonomy can't hold"
    if r["spin_degrees"] is None or r["spin_degrees"] % 180:
        return "spin unknown or not a multiple of 180"
    return None


def export(conn: sqlite3.Connection, out: str | Path) -> tuple[int, Counter]:
    """Write the manifest. Returns (rows written, skipped counts by reason)."""
    conn.row_factory = sqlite3.Row
    rows, skipped = [], Counter()
    for r in conn.execute(CANDIDATES):
        reason = skip_reason(r)
        if reason:
            skipped[reason] += 1
            continue
        unknown = [c for c in COMPONENTS if r[c] is None]
        notes = f"slvsh attempt_trick {r['attempt_trick_id']}"
        if unknown:
            notes += "; not stated: " + ", ".join(unknown)
        rows.append({"clip": r["clip_file"], "trick": r["canonical_name"], "video": r["video"],
                     "rider": r["rider"], "event": r["event"] or "", "notes": notes})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows), skipped


def load_sql(paths: list[str]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    for p in paths:
        conn.executescript(Path(p).read_text(encoding="utf-8"))
    return conn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", help="SQLite database file")
    src.add_argument("--sql", nargs="+", help="build an in-memory database from these .sql files, in order")
    ap.add_argument("--out", required=True, help="manifest.csv to write")
    a = ap.parse_args()
    conn = sqlite3.connect(a.db) if a.db else load_sql(a.sql)
    n, skipped = export(conn, a.out)
    print(f"wrote {n} rows to {a.out}")
    for reason, k in skipped.most_common():
        print(f"  skipped {k}: {reason}")


if __name__ == "__main__":
    main()
