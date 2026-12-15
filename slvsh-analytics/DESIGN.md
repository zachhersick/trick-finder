# SLVSH Analytics: design notes

Written December 2026 as input for a conversation with SLVSH. Everything below is a proposal
unless it says "built" or "tested".

## 1. Two projects, kept apart

| | TrickFinder | SLVSH Analytics |
|---|---|---|
| Goal | Recognise a trick from a clip, as components (takeoff, spin, axis, inversions, grab, landing) | A structured history of SLVSH games: sets, lines, attempts, letters, timestamps |
| Needs ML? | Yes | No. Overlay text (by OCR or from SLVSH's own data) plus human review |
| Status | Personal side project, partly built | Design and schema only |
| Owner | Zach | To be agreed |

The analytics should be useful even if the model never gets good. The two share one thing: clean,
reviewed, single-trick clips with timestamps are exactly what TrickFinder needs as training labels.
So analytics feeds TrickFinder through a one-way export, and nothing flows back.

## 2. Where TrickFinder actually is (for honest framing)

**Built and tested:**
- A pipeline that finds the skier who jumps, tracks them, and detects the airborne phase from
  physics (a ballistic hip arc after camera-motion compensation). Tested on synthetic skiers and a
  handful of Creative Commons videos.
- Labelling tools: a video player, a label queue, one-trick clip splitting, and clip cutting with ffmpeg.
- Training pipelines, including a permission-gated "studio" pipeline for licensed clips. The studio
  pipeline is tested only on synthetic data.

**Storage:** a local SQLite file (`videos`, `clips`, `calls` tables), JSON per analysed video,
and `.npz` pose caches. Nothing is hosted.

**Not demonstrated:**
- Naming tricks correctly on real footage. The model was trained mostly on synthetic skiers. On
  real video almost every call comes out "Jump, trick unclear", and no trained model is in use right now.
- The evaluation ground truth was made by an AI agent and has not been checked by a person.

**The 44-clip SLVSH set:**
- Built from one game (Svancer vs. Koivisto), with labels from the overlay text.
- Every row is flagged `review_required`.
- TrickFinder's current trick format has one grab, no modifiers, no "unknown" for most fields, and
  jumps only. Of the 44 clips, 28 contain things it can't represent: tail taps, nose drags, head
  down/tips down/mork, lead-hand grabs, a 450, butters and rails, name-only labels like "Zero S' S'".
  `export_trickfinder.py` skips those 28 even when approved. The other 16 still leave things
  unstated (no axis on the doubles) or use grabs outside TrickFinder's list (crotch). TrickFinder's
  own label validation has to catch those.
- So the set is a useful start, but not yet training data.

## 3. Architecture

```
SLVSH archive (YouTube ids + metadata)
   |
   |  0. If SLVSH already has the overlay/game data, import it and skip 1-2
   v
1. Find overlay changes: fixed crop per layout version, sample a few frames per second,
   frame differencing to find when the lower third changes
   v
2. OCR on one stable frame per change; keep raw text, confidence, layout version (ocr_reads).
   Read the accept/reject state too (in the one game reviewed, accepted tricks turned green)
   v
3. Normalise: skier aliases -> skiers; overlay shorthand ("SWR DUB 9") -> trick definitions,
   leaving anything not stated as NULL
   v
4. Rebuild the game: sets, lines, attempts, per-trick results, letter events, with timestamps
   v
5. Human review: fix OCR, names, setter/matcher, trick boundaries; approve clips for training
   v
6. SQLite database (Postgres once there are several reviewers or a public site)
   |-> stats and search (queries.sql; a static site or Datasette to start)
   |-> clip export -> TrickFinder manifest.csv (one way)
```

Notes:
- **Step 0 first.** The lower thirds are typed into a graphics system somewhere. If that data (or
  a scoring spreadsheet) exists, importing it beats OCR by a wide margin.
- **Footage stays on YouTube.** The database stores the video id and seconds, and links with
  `&t=<s>s`. Clips are only cut for model training, stored privately, and only with permission.
- **Idempotent.** Each game is keyed by `(platform, external_id, ordinal)`. Re-processing a game
  replaces its rows; raw OCR reads are kept, so corrections don't need the video again.
- **Layout versions.** Overlays change between seasons. Each crop/OCR config is a named template
  and every read records which one it used.

## 4. Schema reasoning (`schema.sql`)

| Table | Why it exists |
|---|---|
| `source_videos` | The stable identifier is platform + external id. Raw platform metadata kept as JSON |
| `skiers`, `skier_aliases` | Overlay spellings vary; aliases map them to one person |
| `games`, `game_participants` | A game, its seats, final letters and winner (NULL when unknown) |
| `tricks`, `trick_grabs`, `trick_modifiers` | A trick definition with nullable components. Grabs and modifiers are ordered child tables, so "lead liu kang", two grabs, or "tail tap ... nose drag" all fit without a fixed vocabulary |
| `sets`, `set_tricks` | A round: who set it, the raw overlay text, and the line as an ordered list of tricks |
| `attempts` | One skier's try at a set: role (set, match, revenge), try number, outcome |
| `attempt_tricks` | Each line position within an attempt: the result (accepted, rejected, not attempted, unknown), the performed trick when known, timestamps, clip file, review status, `training_ok` |
| `footage_segments` | Replays and other angles of the same attempt_trick. Never counted as attempts |
| `game_events` | Ordered letters, dog's lives and game end, each with the score after it |
| `ocr_reads` | Raw OCR text next to its normalised form and what it was linked to |

The decisions that matter:
- **A line is never one trick.** "Kuura landed the tail tap but missed the switch bio 9" is two
  `attempt_tricks` rows: one accepted, one rejected. The attempt fails for game stats; the landed
  component can still become training data.
- **Intended vs performed.** The intended trick comes from the set (`set_tricks`). The performed
  trick is separate and nullable. In the real example, Matej's overlay read "Swerve, Flat 5
  Critical" against a set of "Flat 5 Critical", and both are kept.
- **Unknown is NULL.** "Double 1080" has axis NULL, not "cork". "Switch Cork 450" keeps 450.
- **Provenance on every derived row.** `source`, `confidence` and `review_status` sit on sets,
  attempts and attempt_tricks, so OCR output, imports and later model suggestions can all be
  reviewed the same way.
- **Score stored as state.** Each `game_events` row has both skiers' letters after it. Comebacks,
  lead changes and tied states are then simple queries, and they don't depend on re-implementing
  rules that changed over the years.
- **Rule semantics are not baked in.** Revenge and dog's life are a role and an event kind until
  SLVSH confirms exactly what they mean.

Components as columns plus child tables (rather than one JSON blob) keep search simple ("switch,
1080, japan") and keep data clean. Only the raw platform metadata is stored as JSON.

**Postgres port:**
- `INTEGER PRIMARY KEY` becomes `bigint generated always as identity`
- `REAL` becomes `double precision`, and text dates become `date`
- `metadata_json` becomes `jsonb`; the 0/1 flags become `boolean`
- In the queries, `SUM(cond)` becomes `COUNT(*) FILTER (WHERE cond)`, and `GROUP_CONCAT` becomes `string_agg`

## 5. Which stats are easy, which are not

**Straightforward once games are loaded (`queries.sql`):**
- Most-set tricks, kept apart from attempted and landed, plus distinct games and skiers
- Rarest tricks (within the games loaded)
- Searchable trick table with timestamp links
- Dog's lives per skier
- Final letter gap, tied states, lead changes
- Largest deficit overcome by the winner
- Basic skier profiles: what they set, match rate, favourite grabs

**Need more data or more care:**
- **"Hardest/easiest" tricks.** Match success rate is a start, always shown with n. It mixes up trick
  difficulty with who set it, who matched it, the course and the conditions. A fairer estimate (an
  item-response-style model with skier ability and trick difficulty) needs many games per skier.
- **"Best comebacks"** beyond letter deficit (win probability swings) needs a historical model
  and enough games to fit it.
- **Trends over time and matchup analysis** need most of the archive loaded, or the results mostly
  show coverage gaps.
- **Trick equivalence** ("Dub 10" vs "Double Cork 1080" vs "Dub 10 any axis") needs an agreed
  naming glossary. The schema keeps them apart and lets searches match on components.

## 6. What can be reused from TrickFinder

| Piece | Use here | Caveat |
|---|---|---|
| `labeling/cut.py` (exact-frame ffmpeg cuts) | Cutting one-trick clips from timestamps | Only for training clips, with permission |
| `taxonomy.parse_call` (spoken/overlay shorthand to components) | Starting point for normalising overlay text | Gets about 4 of the 24 distinct labels in the real game right. Needs unknowns, modifiers, multiple grabs, rails/butters first |
| `do_not_use.txt` + sha256 fingerprints | Same pattern for footage that must never be used | |
| Label queue UI | Model for a review screen | Built around one clip and one trick; not lines or games |
| Air detection (`phases.py`) | Later: tightening trick start/end times | Not evaluated on SLVSH footage |

**Still to build:** overlay change detection, OCR, the shorthand glossary and normaliser, game
reconstruction, a review tool for games, an ingest/load script, a search page, and anything hosted.

## 7. Smallest useful proof of concept

1. **Ask SLVSH what data already exists** (questions in section 9).
2. **Hand-enter 2 or 3 games** into a one-row-per-trick spreadsheet, load them with a small script,
   and run the queries. This tests the schema against the real rules and times how long a game takes
   to enter by hand.
3. **OCR-assist the same games** and compare against the hand-entered version. Measure accuracy
   and correction time before scaling.
4. **Put a search page in front of it.** A static page or Datasette over the SQLite file is enough
   to show the "find every switch dub 10 japan" use case.
5. Only then decide on hosting, Postgres, and how many games to backfill.

## 8. Risks and open questions

- **Rules:**
  - Setting, matching, revenge, dog's lives, letters and acceptance may have changed across seasons.
  - The schema avoids encoding them, but the stats depend on getting them right.
- **Overlay variation:**
  - Layouts, fonts and shorthand differ by season.
  - The OCR will have trouble with shorthand ("UN B3S", "ZERO S' S'").
- **Boundaries:**
  - The overlay says what was set, not when each trick in a line starts and ends.
  - Timestamps need a person, or later help from TrickFinder's air detection.
- **Replays and angles:** these must be linked to the original attempt, not counted again.
- **Label quality:**
  - Accepted means the judge accepted it, not that the label is exact (axis "any", grab style).
  - Rejected tricks have no known performed trick.
- **Small samples:** many tricks appear once. Every rate must show n.
- **Scope and permissions:**
  - The original permission covered personal, noncommercial use of clips for a model.
  - A shared dataset, a public site, or anything commercial needs its own agreement: footage use,
    data and code ownership, hosting, maintenance.
- **Maintenance:** a student side project can't promise uptime. The design should work as a
  static export as easily as a hosted app.

## 9. Questions for SLVSH

1. Does the lower-third text exist anywhere as data (graphics system, run sheets, spreadsheets)? In
   what format, and for which seasons?
2. Where do the current win/loss and letters stats live? Could they seed the games table?
3. Roughly how many games are there, and how often did the overlay layout change?
4. What are the exact rules for setting, matching, letters, revenge and dog's lives, and when did they change?
5. What do the overlay states mean (for example green for accepted), and is acceptance recorded anywhere?
6. Is there a house glossary for shorthand like "UN B3S", "Zero S' S'" or "mork"?
7. How common are replays and alternate angles within a game video?
8. Is this an internal tool, or something public on the site? Who would host and maintain it?
9. If clips or data are shared beyond personal use, what terms would SLVSH want?
