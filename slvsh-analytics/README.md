# SLVSH Analytics (proposal)

A proposed database for SLVSH games: who set what, who matched it, which tricks in a line were
accepted, letters, and the timestamp of every trick in the original video. It would support game
stats (most common sets, rarest tricks, match success rates, comebacks, closest games, dog's lives)
and a searchable trick table that links straight to the moment in the YouTube video.

**Status: design and a runnable schema only.** Nothing here is hosted, there is no OCR or ingestion
code yet, and nothing has been agreed with SLVSH. The folder is self-contained so it can move to its
own repository if the collaboration goes ahead.

It does not depend on TrickFinder (the trick-recognition side project in the rest of this repo). The
only link is one-way: `export_trickfinder.py` can turn reviewed single-trick clips into a training
manifest for TrickFinder.

## What's here

| File | What it is |
|---|---|
| [DESIGN.md](DESIGN.md) | Architecture, schema reasoning, MVP, risks, and questions for SLVSH |
| [schema.sql](schema.sql) | SQLite schema (written to port to Postgres) |
| [examples/svancer_koivisto.sql](examples/svancer_koivisto.sql) | One real game (YouTube `oi14HRb-J3o`) built from the 44-clip annotation set. Metadata only, no footage. Every row is marked `needs_review`. **Local only (git-ignored):** it's SLVSH-derived data, not shared publicly without their OK. Tests that need it skip when it's absent |
| [examples/synthetic_game.sql](examples/synthetic_game.sql) | A made-up game with letters and a dog's life, to exercise the scoring queries |
| [queries.sql](queries.sql) | Example stats and search queries |
| [export_trickfinder.py](export_trickfinder.py) | One-way export of approved clips to a TrickFinder studio `manifest.csv` |
| [tests/test_schema.py](tests/test_schema.py) | Loads everything into in-memory SQLite and checks the behaviour that matters |

## Try it

Only the Python standard library is needed (plus pytest for the tests).

```powershell
.\.venv\Scripts\python -m pytest slvsh-analytics/tests
```

Build a database file and query it:

```powershell
cd slvsh-analytics
python -c "import sqlite3,pathlib; c=sqlite3.connect('demo.db'); [c.executescript(pathlib.Path(f).read_text(encoding='utf-8')) for f in ('schema.sql','examples/svancer_koivisto.sql','examples/synthetic_game.sql')]"
```

Then open `demo.db` in any SQLite browser (or [Datasette](https://datasette.io/), which gives a
searchable web view of a SQLite file with no extra code) and run the queries from `queries.sql`.

Export approved clips for TrickFinder:

```powershell
python export_trickfinder.py --db demo.db --out manifest.csv
```

In the examples nothing is approved for training yet, so this writes 0 rows. That's intended.

## Caveats on the real example

- Labels came from the on-screen overlay, read with ChatGPT plus visual timing. None were checked
  frame by frame.
- Who set each round is inferred as "first skier on screen", which is not always right.
- The annotation set has no letters or final score, so those are left unknown (NULL).
- What "revenge" and "dog's life" mean in the rules still has to be confirmed with SLVSH.
