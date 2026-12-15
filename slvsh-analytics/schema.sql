-- SLVSH Analytics: proposed schema (SQLite now; see DESIGN.md for the Postgres port).
--
-- Rules this schema is built around:
--   * A line is not a trick. A set holds an ordered list of tricks (set_tricks).
--   * What was set is not what was performed. attempt_tricks keeps the line
--     position (the intended trick) and, separately, the performed trick.
--   * Unknown stays unknown. Every trick component is nullable; NULL means
--     "not known", never "none" or a default.
--   * One attempt is counted once. Replays and alternate angles are extra
--     footage segments of the same attempt_trick, not new attempts.
--   * Every row that came from OCR, an import or a model carries its source,
--     a confidence and a review status, so a person can correct it later
--     without re-processing the video.
--
-- Run with:  PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Footage and people
-- ---------------------------------------------------------------------------
CREATE TABLE source_videos (
  id            INTEGER PRIMARY KEY,
  platform      TEXT NOT NULL DEFAULT 'youtube',   -- 'youtube', 'example', 'file', ...
  external_id   TEXT NOT NULL,                     -- e.g. the YouTube video id
  url           TEXT,
  title         TEXT,
  published_on  TEXT,                              -- ISO date
  duration_s    REAL,
  fps           REAL,
  metadata_json TEXT,                              -- raw platform metadata, kept as-is
  UNIQUE (platform, external_id)
);

CREATE TABLE skiers (
  id           INTEGER PRIMARY KEY,
  display_name TEXT NOT NULL UNIQUE
);

-- Names as they appear on overlays, in titles and in OCR output.
CREATE TABLE skier_aliases (
  skier_id INTEGER NOT NULL REFERENCES skiers(id),
  alias    TEXT NOT NULL UNIQUE,                   -- stored lower-case
  PRIMARY KEY (skier_id, alias)
);

-- ---------------------------------------------------------------------------
-- Games
-- ---------------------------------------------------------------------------
CREATE TABLE games (
  id              INTEGER PRIMARY KEY,
  source_video_id INTEGER NOT NULL REFERENCES source_videos(id),
  ordinal         INTEGER NOT NULL DEFAULT 1,      -- in case one video holds several games
  title           TEXT,
  season          TEXT,
  event_name      TEXT,
  location        TEXT,
  played_on       TEXT,
  format_version  TEXT,                            -- which rule set / overlay layout applied
  review_status   TEXT NOT NULL DEFAULT 'unreviewed'
                  CHECK (review_status IN ('unreviewed', 'needs_review', 'reviewed')),
  notes           TEXT,
  UNIQUE (source_video_id, ordinal)
);

CREATE TABLE game_participants (
  game_id       INTEGER NOT NULL REFERENCES games(id),
  skier_id      INTEGER NOT NULL REFERENCES skiers(id),
  seat          INTEGER NOT NULL CHECK (seat >= 1),
  final_letters INTEGER CHECK (final_letters >= 0),   -- NULL = not known
  is_winner     INTEGER CHECK (is_winner IN (0, 1)),  -- NULL = not known
  PRIMARY KEY (game_id, skier_id),
  UNIQUE (game_id, seat)
);

-- ---------------------------------------------------------------------------
-- Trick definitions
-- ---------------------------------------------------------------------------
-- One row per distinct trick description. Two labels that say different
-- amounts ("Double 1080" vs "Double Cork 1080") are different rows: the first
-- simply has axis NULL. Searches match on components, so both turn up for
-- "double 1080".
CREATE TABLE tricks (
  id                INTEGER PRIMARY KEY,
  canonical_name    TEXT NOT NULL UNIQUE,
  feature_type      TEXT CHECK (feature_type IN ('jump', 'rail', 'butter', 'other')),
  takeoff           TEXT CHECK (takeoff IN ('forward', 'switch')),
  direction         TEXT CHECK (direction IN ('left', 'right')),
  spin_degrees      INTEGER CHECK (spin_degrees >= 0),    -- free integer: 450 is allowed
  axis              TEXT,          -- 'flat', 'cork', 'bio', 'rodeo', 'misty', 'backflip', ...; free text on purpose
  inversions        INTEGER CHECK (inversions >= 0),
  landing           TEXT CHECK (landing IN ('forward', 'switch')),
  definition_status TEXT NOT NULL DEFAULT 'partial'
                    CHECK (definition_status IN ('complete', 'partial', 'raw')),
                    -- raw = only the name is known, nothing decomposed yet
  notes             TEXT
);

CREATE TABLE trick_grabs (
  trick_id INTEGER NOT NULL REFERENCES tricks(id),
  ord      INTEGER NOT NULL,                       -- order within the trick
  grab     TEXT NOT NULL,                          -- 'japan', 'safety', 'liu kang', 'crotch', ...
  hand     TEXT,                                   -- 'lead', 'trail', 'same', 'opposite', NULL = not stated
  PRIMARY KEY (trick_id, ord)
);

CREATE TABLE trick_modifiers (
  trick_id INTEGER NOT NULL REFERENCES tricks(id),
  ord      INTEGER NOT NULL,
  modifier TEXT NOT NULL,                          -- 'tail tap', 'nose drag', 'head down', 'blender', ...
  phase    TEXT CHECK (phase IN ('entry', 'air', 'exit')),  -- NULL = not stated
  PRIMARY KEY (trick_id, ord)
);

-- ---------------------------------------------------------------------------
-- What was set, and who tried it
-- ---------------------------------------------------------------------------
-- A set is one round: one skier calls a trick or a line.
CREATE TABLE sets (
  id               INTEGER PRIMARY KEY,
  game_id          INTEGER NOT NULL REFERENCES games(id),
  seq              INTEGER NOT NULL,               -- order within the game
  setter_skier_id  INTEGER REFERENCES skiers(id),  -- NULL = not known
  announced_text   TEXT,                           -- overlay text, exactly as read
  source           TEXT NOT NULL DEFAULT 'manual'
                   CHECK (source IN ('manual', 'ocr', 'import', 'model', 'slvsh')),
  confidence       REAL CHECK (confidence BETWEEN 0 AND 1),
  review_status    TEXT NOT NULL DEFAULT 'unreviewed'
                   CHECK (review_status IN ('unreviewed', 'needs_review', 'reviewed')),
  notes            TEXT,
  UNIQUE (game_id, seq)
);

-- The line: position 1, 2, 3 ... of a set.
CREATE TABLE set_tricks (
  set_id   INTEGER NOT NULL REFERENCES sets(id),
  pos      INTEGER NOT NULL CHECK (pos >= 1),
  trick_id INTEGER NOT NULL REFERENCES tricks(id),
  notes    TEXT,                                   -- e.g. "any axis allowed"
  PRIMARY KEY (set_id, pos)
);

-- One skier's try at a set.
CREATE TABLE attempts (
  id            INTEGER PRIMARY KEY,
  set_id        INTEGER NOT NULL REFERENCES sets(id),
  skier_id      INTEGER NOT NULL REFERENCES skiers(id),
  role          TEXT NOT NULL
                CHECK (role IN ('set', 'match', 'revenge', 'unknown')),
  try_no        INTEGER NOT NULL DEFAULT 1,        -- second try after a dog's life, etc.
  outcome       TEXT NOT NULL DEFAULT 'unknown'
                CHECK (outcome IN ('landed', 'failed', 'unknown')),
  t_start       REAL,                              -- seconds in the game's source video
  t_end         REAL,
  source        TEXT NOT NULL DEFAULT 'manual'
                CHECK (source IN ('manual', 'ocr', 'import', 'model', 'slvsh')),
  confidence    REAL CHECK (confidence BETWEEN 0 AND 1),
  review_status TEXT NOT NULL DEFAULT 'unreviewed'
                CHECK (review_status IN ('unreviewed', 'needs_review', 'reviewed')),
  notes         TEXT,
  UNIQUE (set_id, skier_id, role, try_no)
);

-- Each line position within an attempt. The intended trick is set_tricks
-- (attempt -> set, pos). performed_trick_id is what the skier actually did,
-- when known; it can differ from the intended trick or stay NULL.
CREATE TABLE attempt_tricks (
  id                 INTEGER PRIMARY KEY,
  attempt_id         INTEGER NOT NULL REFERENCES attempts(id),
  pos                INTEGER NOT NULL CHECK (pos >= 1),
  performed_trick_id INTEGER REFERENCES tricks(id),
  result             TEXT NOT NULL DEFAULT 'unknown'
                     CHECK (result IN ('accepted', 'rejected', 'not_attempted', 'unknown')),
  t_start            REAL,                         -- primary (live) footage of this trick
  t_end              REAL,
  clip_file          TEXT,                         -- extracted one-trick clip, if one exists
  source             TEXT NOT NULL DEFAULT 'manual'
                     CHECK (source IN ('manual', 'ocr', 'import', 'model', 'slvsh')),
  confidence         REAL CHECK (confidence BETWEEN 0 AND 1),
  review_status      TEXT NOT NULL DEFAULT 'unreviewed'
                     CHECK (review_status IN ('unreviewed', 'needs_review', 'reviewed')),
  training_ok        INTEGER NOT NULL DEFAULT 0 CHECK (training_ok IN (0, 1)),
                     -- a person approved this clip as model training data
  notes              TEXT,
  UNIQUE (attempt_id, pos)
);

-- Extra footage of the same attempt_trick: replays, other camera angles.
-- Never counted as attempts.
CREATE TABLE footage_segments (
  id                INTEGER PRIMARY KEY,
  attempt_trick_id  INTEGER NOT NULL REFERENCES attempt_tricks(id),
  source_video_id   INTEGER NOT NULL REFERENCES source_videos(id),
  t_start           REAL NOT NULL,
  t_end             REAL NOT NULL,
  kind              TEXT NOT NULL CHECK (kind IN ('replay', 'alt_angle', 'slow_motion', 'other'))
);

-- ---------------------------------------------------------------------------
-- Game state
-- ---------------------------------------------------------------------------
-- Ordered changes to the score. letters_seat1/2 hold the score *after* the
-- event (NULL when not known), so comeback and closeness queries need no
-- replaying of rules. What revenge and dog's life mean exactly is still to be
-- confirmed with SLVSH; the event kinds below are placeholders until then.
CREATE TABLE game_events (
  id            INTEGER PRIMARY KEY,
  game_id       INTEGER NOT NULL REFERENCES games(id),
  seq           INTEGER NOT NULL,
  t             REAL,                              -- seconds in the source video
  kind          TEXT NOT NULL
                CHECK (kind IN ('letter', 'letter_removed', 'dogs_life', 'game_end', 'other')),
  skier_id      INTEGER REFERENCES skiers(id),     -- who the event happened to
  attempt_id    INTEGER REFERENCES attempts(id),   -- the attempt that caused it
  letters_seat1 INTEGER CHECK (letters_seat1 >= 0),
  letters_seat2 INTEGER CHECK (letters_seat2 >= 0),
  notes         TEXT,
  UNIQUE (game_id, seq)
);

-- ---------------------------------------------------------------------------
-- Raw OCR output, kept next to what it was normalised into
-- ---------------------------------------------------------------------------
CREATE TABLE ocr_reads (
  id               INTEGER PRIMARY KEY,
  source_video_id  INTEGER NOT NULL REFERENCES source_videos(id),
  t_start          REAL NOT NULL,                  -- first frame the text was on screen
  t_end            REAL,
  region           TEXT,                           -- which overlay box, e.g. 'lower_third'
  template_version TEXT,                           -- overlay layout the crop came from
  raw_text         TEXT NOT NULL,
  confidence       REAL CHECK (confidence BETWEEN 0 AND 1),
  normalized_text  TEXT,
  set_id           INTEGER REFERENCES sets(id),    -- what it was linked to, if anything
  attempt_id       INTEGER REFERENCES attempts(id),
  review_status    TEXT NOT NULL DEFAULT 'unreviewed'
                   CHECK (review_status IN ('unreviewed', 'needs_review', 'reviewed'))
);

-- ---------------------------------------------------------------------------
-- Indexes for the common lookups
-- ---------------------------------------------------------------------------
CREATE INDEX idx_games_video          ON games(source_video_id);
CREATE INDEX idx_sets_game            ON sets(game_id, seq);
CREATE INDEX idx_set_tricks_trick     ON set_tricks(trick_id);
CREATE INDEX idx_attempts_set         ON attempts(set_id);
CREATE INDEX idx_attempts_skier       ON attempts(skier_id);
CREATE INDEX idx_attempt_tricks_perf  ON attempt_tricks(performed_trick_id);
CREATE INDEX idx_tricks_components    ON tricks(takeoff, spin_degrees, inversions, axis);
CREATE INDEX idx_trick_grabs_grab     ON trick_grabs(grab);
CREATE INDEX idx_game_events_game     ON game_events(game_id, seq);
CREATE INDEX idx_ocr_reads_video      ON ocr_reads(source_video_id, t_start);

-- The intended trick next to the performed one, per line position.
CREATE VIEW attempt_trick_detail AS
SELECT
  at.id                 AS attempt_trick_id,
  a.id                  AS attempt_id,
  s.id                  AS set_id,
  s.game_id             AS game_id,
  at.pos                AS pos,
  a.skier_id            AS skier_id,
  a.role                AS role,
  a.outcome             AS attempt_outcome,
  st.trick_id           AS intended_trick_id,
  at.performed_trick_id AS performed_trick_id,
  at.result             AS result,
  at.t_start            AS t_start,
  at.t_end              AS t_end,
  at.review_status      AS review_status,
  at.training_ok        AS training_ok,
  at.clip_file          AS clip_file
FROM attempt_tricks at
JOIN attempts a   ON a.id = at.attempt_id
JOIN sets s       ON s.id = a.set_id
JOIN set_tricks st ON st.set_id = s.id AND st.pos = at.pos;
