"""Schema, examples and queries load and behave. Standard library only.

Run:  python -m pytest slvsh-analytics/tests
"""

from __future__ import annotations

import csv
import importlib.util
import re
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL_VIDEO = "oi14HRb-J3o"
REAL_FILE = ROOT / "examples" / "svancer_koivisto.sql"
# The real game is SLVSH-derived data. It stays local (git-ignored) until SLVSH agrees
# to share it, so tests that need it skip in CI and on fresh clones.
needs_real = pytest.mark.skipif(not REAL_FILE.exists(), reason="real SLVSH example is local only (git-ignored)")
SYNTH = "Synthetic: A vs. B"


def load(*files: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    for f in files:
        conn.executescript((ROOT / f).read_text(encoding="utf-8"))
    return conn


@pytest.fixture
def db() -> sqlite3.Connection:
    files = ["schema.sql", "examples/synthetic_game.sql"]
    if REAL_FILE.exists():
        files.insert(1, "examples/svancer_koivisto.sql")
    return load(*files)


def queries() -> dict[str, str]:
    text = (ROOT / "queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


PARAMS = {"min_n": None, "takeoff": None, "spin": None, "inversions": None, "axis": None,
          "grab": None, "skier": None, "result": None}


def run(db, name: str, **params) -> list[sqlite3.Row]:
    sql = queries()[name]
    used = set(re.findall(r":(\w+)", sql))
    return db.execute(sql, {k: v for k, v in {**PARAMS, **params}.items() if k in used}).fetchall()


def test_everything_loads_with_valid_foreign_keys(db):
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@needs_real
def test_examples_load_in_either_order():
    a = load("schema.sql", "examples/synthetic_game.sql", "examples/svancer_koivisto.sql")
    assert a.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 2


@needs_real
def test_real_game_matches_the_44_clip_dataset(db):
    clips = db.execute("""SELECT COUNT(*) FROM attempt_trick_detail d JOIN games g ON g.id = d.game_id
                          JOIN source_videos v ON v.id = g.source_video_id
                          WHERE v.external_id = ? AND d.result = 'accepted' AND d.clip_file IS NOT NULL""",
                       (REAL_VIDEO,)).fetchone()[0]
    assert clips == 44
    revenge = db.execute("""SELECT COUNT(*) FROM attempt_trick_detail
                            WHERE role = 'revenge' AND result = 'accepted'""").fetchone()[0]
    assert revenge == 3
    # Nothing in the real example has been checked by a person yet.
    assert db.execute("""SELECT COUNT(*) FROM attempt_trick_detail d JOIN games g ON g.id = d.game_id
                         WHERE g.title NOT LIKE 'Synthetic%' AND d.review_status = 'reviewed'""").fetchone()[0] == 0


@needs_real
def test_failed_line_keeps_its_landed_component(db):
    # Round 5: Kuura landed the tail tap, then the switch bio 9 was not accepted.
    rows = db.execute("""SELECT d.pos, d.result, d.attempt_outcome, d.clip_file
                         FROM attempt_trick_detail d JOIN sets s ON s.id = d.set_id
                         JOIN skiers k ON k.id = d.skier_id
                         WHERE s.seq = 5 AND k.display_name = 'Kuura Koivisto' ORDER BY d.pos""").fetchall()
    assert [r["result"] for r in rows] == ["accepted", "rejected"]
    assert {r["attempt_outcome"] for r in rows} == {"failed"}
    assert rows[0]["clip_file"].endswith("018_tail_tap_flat_540_mute.mp4")


@needs_real
def test_intended_and_performed_can_differ(db):
    r = db.execute("""SELECT ti.canonical_name AS intended, tp.canonical_name AS performed
                      FROM attempt_trick_detail d
                      JOIN tricks ti ON ti.id = d.intended_trick_id
                      JOIN tricks tp ON tp.id = d.performed_trick_id
                      WHERE ti.id <> tp.id""").fetchall()
    assert [(x["intended"], x["performed"]) for x in r] == [("Flat 540 Critical", "Swerve Flat 540 Critical")]
    # Rejected tricks: what was actually done is unknown, so performed stays NULL.
    assert db.execute("""SELECT COUNT(*) FROM attempt_tricks
                         WHERE result = 'rejected' AND performed_trick_id IS NOT NULL""").fetchone()[0] == 0


@needs_real
def test_unknowns_stay_null(db):
    dub10 = db.execute("SELECT * FROM tricks WHERE canonical_name = 'Double 1080'").fetchone()
    assert dub10["axis"] is None and dub10["takeoff"] is None and dub10["inversions"] == 2
    assert db.execute("SELECT COUNT(*) FROM trick_grabs tg JOIN tricks t ON t.id = tg.trick_id "
                      "WHERE t.canonical_name = 'Double 1080'").fetchone()[0] == 0
    cork450 = db.execute("SELECT spin_degrees FROM tricks WHERE canonical_name = 'Switch Cork 450'").fetchone()
    assert cork450["spin_degrees"] == 450
    real = db.execute("""SELECT p.final_letters, p.is_winner FROM game_participants p JOIN games g ON g.id = p.game_id
                         WHERE g.title NOT LIKE 'Synthetic%'""").fetchall()
    assert all(r["final_letters"] is None and r["is_winner"] is None for r in real)


@needs_real
def test_replays_do_not_double_count(db):
    before = {r["canonical_name"]: tuple(r) for r in run(db, "trick_frequency")}
    at = db.execute("SELECT attempt_trick_id, game_id, t_start FROM attempt_trick_detail "
                    "WHERE clip_file LIKE '%041_switch_double_1080_japan%'").fetchone()
    vid = db.execute("SELECT source_video_id FROM games WHERE id = ?", (at["game_id"],)).fetchone()[0]
    db.execute("INSERT INTO footage_segments (attempt_trick_id, source_video_id, t_start, t_end, kind) "
               "VALUES (?, ?, ?, ?, 'replay')", (at["attempt_trick_id"], vid, 700.0, 705.0))
    after = {r["canonical_name"]: tuple(r) for r in run(db, "trick_frequency")}
    assert before == after


def test_every_query_runs(db):
    names = queries()
    assert {"trick_frequency", "rarest_tricks", "match_success_rate", "search_tricks", "closest_games",
            "comebacks", "dogs_lives", "skier_profile", "review_queue"} <= set(names)
    for name in names:
        run(db, name)


@needs_real
def test_trick_frequency_separates_set_attempted_landed(db):
    rows = {r["canonical_name"]: r for r in run(db, "trick_frequency")}
    gap = rows["Gap"]  # set in rounds 1 and 11, landed by both skiers both times
    assert (gap["times_set"], gap["times_attempted"], gap["times_landed"], gap["skiers_landed"]) == (2, 4, 4, 2)
    bio12 = rows["Bio 1260 Safety"]
    assert (bio12["times_set"], bio12["times_attempted"], bio12["times_landed"]) == (1, 2, 1)


@needs_real
def test_match_success_rate_reports_n(db):
    rows = {r["canonical_name"]: r for r in run(db, "match_success_rate", min_n=2)}
    assert all(r["n"] >= 2 for r in rows.values())
    assert rows["Switch Bio 900 Japan"]["success_rate"] == 0.0


@needs_real
def test_search_by_components_links_to_the_moment(db):
    rows = run(db, "search_tricks", takeoff="switch", spin=1080, inversions=2, grab="japan", result="accepted")
    real = [r for r in rows if r["link"]]
    assert {r["skier"] for r in real} == {"Matej Svancer", "Kuura Koivisto"}
    assert any(r["link"] == f"https://www.youtube.com/watch?v={REAL_VIDEO}&t=581s" for r in real)
    assert all(r["opponent"] and r["opponent"] != r["skier"] for r in real)


def test_scoring_queries_on_the_synthetic_game(db):
    cb = {r["title"]: r for r in run(db, "comebacks")}
    assert cb[SYNTH]["winner"] == "Example Skier B" and cb[SYNTH]["max_deficit_overcome"] == 3
    close = {r["title"]: r for r in run(db, "closest_games")}
    assert close[SYNTH]["final_gap"] == 2
    assert close[SYNTH]["lead_changes"] == 1 and close[SYNTH]["tied_states"] == 1
    assert close[SYNTH]["both_on_last_letter"] == 0
    dogs = {r["display_name"]: r for r in run(db, "dogs_lives")}
    assert dogs["Example Skier A"]["dogs_lives"] == 1 and dogs["Example Skier A"]["landed"] == 1


def _exporter():
    spec = importlib.util.spec_from_file_location("export_trickfinder", ROOT / "export_trickfinder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_real
def test_export_only_takes_approved_rows_it_can_represent(db, tmp_path):
    exp = _exporter()
    out = tmp_path / "manifest.csv"
    n, skipped = exp.export(db, out)
    assert n == 0 and not skipped  # nothing reviewed and approved for training yet

    # A person reviews every accepted clip of the real game and approves it.
    db.execute("""UPDATE attempt_tricks SET review_status = 'reviewed', training_ok = 1
                  WHERE result = 'accepted' AND clip_file IS NOT NULL""")
    n, skipped = exp.export(db, out)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n and n + sum(skipped.values()) == 44
    assert list(rows[0]) == exp.COLUMNS
    tricks = {r["trick"] for r in rows}
    assert "Switch Bio 900 Japan" in tricks and "Double 1080" in tricks
    assert not tricks & {"Tail Tap Flat 540 Mute", "Bio 900 Lead Liu Kang", "Switch Cork 450",
                         "Gap", "Nosebutter 540", "Zero S' S'"}
    assert skipped["has modifiers the taxonomy can't hold"] > 0
    dub10 = next(r for r in rows if r["trick"] == "Double 1080")
    assert "not stated: " in dub10["notes"] and "axis" in dub10["notes"]
    assert {r["video"] for r in rows} == {REAL_VIDEO}


def test_folder_does_not_depend_on_trickfinder():
    for p in ROOT.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+trickfinder", text, flags=re.M), p
