# SLVSH Analytics (proposal)

A proposed database for SLVSH games: who set what, who matched it, which tricks in a line were
accepted, letters, and the timestamp of every trick in the original video. It would support game
stats (most common sets, rarest tricks, match success rates, comebacks, closest games, dog's lives)
and a searchable trick table that links straight to the moment in the YouTube video.

**Status: design, a runnable schema, and a local labeling tool.** Nothing here is hosted, there is no
OCR yet, and nothing has been agreed with SLVSH. The folder is self-contained so it can move to its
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
| [labeler/](labeler/server.py) | Local labeling dashboard: slice game videos into tricks and label them from the keyboard (below) |
| [tests/](tests/test_schema.py) | Schema, queries, exporter, labeler API and parser tests |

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

## Labeler: slice a game into tricks

A local web page for labeling SLVSH games quickly. It writes straight into this schema, so every label
carries the game structure (round, set/match/revenge, line position, accepted/rejected) and can become
a training clip for TrickFinder. Standard library only; ffmpeg (on PATH, or `pip install
imageio-ffmpeg`) is needed only for cutting clips.

```powershell
# put game videos in slvsh-analytics\local\videos (git-ignored), then:
.\.venv\Scripts\python slvsh-analytics\labeler\server.py
# open http://127.0.0.1:8765
```

Options: `--videos <folder>` to use videos elsewhere, `--db <file>` (default `local/slvsh.db`).

**Workflow**
1. Pick a video, create its game (title, the two skiers, YouTube id for timestamp links, frame rate).
   Set **Crop %** so the red band covers the overlay text: cut clips drop that band, so the model never
   sees the answer.
2. For each trick: play to just before takeoff, press `I`; just after landing, `O`. Choose the skier
   (`1`/`2`) and role (`S` set, `M` match, `R` revenge), type the trick (`T`, overlay shorthand like
   `SW DUB 10 JAPAN` works), check the components it filled in, then `A` (accepted) or `X` (rejected).
3. After a set, the form moves to the other skier's match with the set trick filled in. For a line,
   `P` moves to the next trick in it. `N` starts the next round.
4. If a skier did something other than what was set, type it under **Performed something else?**.
   A rejected trick with nothing there is stored as "performed: unknown", never guessed.
5. Optional: add letters and dog's lives at the current time (they feed the comeback and closeness stats).
6. Training: filter **Accepted, not reviewed**, check each clip, tick **Train**. The TrickFinder
   column says whether the current TrickFinder taxonomy can use the label, or why not. Then
   **Cut clips** (into `local/clips/`) and **Export manifest** (`local/manifest.csv`, for a TrickFinder
   studio project, which still needs its `permission.json`).

Keys: `Space` play/pause, `,` `.` one frame (Shift: 10), `←` `→` 2 s, `[` `]` speed, `J` `L` previous/next
labelled trick. Click a row or a bar on the scrub strip to edit it.

Everything it writes stays in `slvsh-analytics/local/` (git-ignored). SLVSH footage is used for a
personal, noncommercial project only and is never committed.

## Caveats on the real example

- Labels came from the on-screen overlay, read with ChatGPT plus visual timing. None were checked
  frame by frame.
- Who set each round is inferred as "first skier on screen", which is not always right.
- The annotation set has no letters or final score, so those are left unknown (NULL).
- What "revenge" and "dog's life" mean in the rules still has to be confirmed with SLVSH.
