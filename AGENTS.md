# AGENTS.md: Trick Finder

Notes for AI agents and humans working on this repo. Read this before changing anything.

## What this is

A **personal, noncommercial side project** (Zach Hersick). Give it a video of a skier hitting a jump
and it breaks the trick into **components** (takeoff, axis, inversions, spin, direction, grab,
landing) and composes a name ("Japan 3", "Switch Double Cork 10 Mute"). It finds the person who
actually jumps, detects the air from physics, and makes **exactly one call per jump** just after
landing, with per-component probabilities. Riding, standing around and rail/box jibs are **not**
calls. Clips go to a label queue so the model can be trained on real footage.

The long-term goal: upload a video of yourself skiing and get an accurate breakdown of the trick.

Product decisions (from the user):
- A plain jump is a trick ("Straight Air").
- Rails and boxes count as "no trick" for now.
- One call per jump, locked right after landing.
- The athlete is chosen automatically as the person who actually jumps; you can click to override.
- **No copyrighted footage** without permission (see Data policy).
- Not a broadcast product. The live camera/RTSP/WebSocket path, run sheet and "broadcasters"
  framing were removed on 2026-12-14 (recoverable from the baseline commit `cc1572e`).

## Current status (be honest about this, in code comments, docs and emails)

- **Built and tested:** skier detection/tracking, pose, camera stabilisation, physics-based air
  detection, one call per jump, the component taxonomy, a heuristic predictor, a small temporal
  transformer with a training pipeline (local + Colab), the video player, labelling tools, the
  permission-gated studio pipeline. Tests run on synthetic skiers and a handful of CC videos.
- **Not demonstrated:** naming tricks accurately on real footage. The model has been trained mostly
  on synthetic skiers. On real footage nearly every call reads "Jump, trick unclear". `models/` is
  empty right now (no trained model in the repo). The eval ground truth (`data/eval/events.json`)
  was made by an AI agent and has never had a human pass.
- **Real labels:** a handful of clips from CC videos. The ones an AI read from still frames
  (`origin = "visual"`) are `proposed`, not `confirmed`. Only clips a person confirmed count.
- **SLVSH:** see "Training studio" and "Known taxonomy gaps" below. Analytics work for SLVSH
  (games, lines, attempts, letters) is a separate thing: `slvsh-analytics/` is a proposal and does
  not import from this package. This repo is public: SLVSH clips, models and SLVSH-derived data
  (`slvsh-analytics/examples/svancer_koivisto.sql`) are git-ignored and must stay that way.
  `slvsh-analytics/labeler/` is a local labeling dashboard for SLVSH games (stdlib server + vanilla JS,
  writes the analytics schema). Its database, videos, cut clips and manifest live in
  `slvsh-analytics/local/` (git-ignored). Clips it exports reach TrickFinder only through the studio
  permission gate.

## Architecture

```
source: a recorded video file, analysed at <= 30 fps
  -> inference/frames.py   FrameProcessor -> FrameObs per frame:
       pose/estimator.py     YOLOX person detect + RTMPose Halpe-26 for the 4 largest people
       features/camera.py    background LK flow -> camera step (2x3) + shot-cut flag
       frames.appearance     clothing-colour histogram per person (re-identification)
  -> inference/scene.py    SceneRunner (shared by recorded-video analysis AND eval):
       inference/tracking.py MultiTracker: everyone in frame, IoU + motion + jacket colour,
                             ids revived after shot cuts by appearance, helmet-cam bodies dropped
       one EventAnalyzer per track; the ATHLETE = the track that jumps
       call accepted only from the featured skier (biggest or camera-centred) or the locked one
       duplicate calls for one jump (track switches) merged after a 0.5 s settle
  -> inference/events.py   EventAnalyzer: per-frame airborne evidence -> state machine
       phases.py             evidence = ballistic hip arc (physics) or unmistakable aerial rotation
       idle/riding -> airborne -> landing (0.5 s hold) -> ONE decision -> riding
       decision = call | no_trick, gated by the predictor's jump_prob
       heuristics.py         in-air partial reads + no-training fallback predictor
       model_predictor.py    trained model (ONNX): is_jump gate + joint decoding
  -> taxonomy.py           components -> trick name
  -> analysis/jobs.py      recorded videos: cache once, replay the scene, write data/analysis/<id>.json
  -> api/main.py           FastAPI REST
  -> web/                  React dashboard: Videos (scrubbable player), Label
```

### Recorded videos: the player (v0.3)
`POST /api/videos/{id}/analyze` starts a job that caches the video, then replays it through the
scene. Re-runs with a different athlete reuse the cache and take seconds. The output is
`data/analysis/<id>.json`:
- per frame: the athlete's box and pose, and every track's box
- one event per jump: `t0`, `t1`, `lock_t`, `name`, `guess`, `certain`, `track_id`, plus in-air `reads`

`views/PlayerView.tsx` uses a native `<video>` with an overlay canvas:
- **Seeking:** scrub bar with trick markers; click or drag to seek
- **Speed:** 0.25× to 2×
- **Keys:** frame-step `,` `.`; previous/next trick `J` `L`; ±5 s with the arrow keys
- **Trick caption** (`components/LowerThird.tsx`): appears at `lock_t` and stays 3 s, or until the next trick starts

Clicking a person sends `POST /api/videos/{id}/athlete {t,x,y}`, which locks that track. The lock
persists until "Back to automatic", even while the person is out of shot. Player time also follows
the video's `timeupdate`/`seeked` events, because requestAnimationFrame stops in background tabs.

`inference/registry.py` picks the predictor: `models/trick_temporal.onnx` if its meta `version`,
taxonomy and feature size match, else `HeuristicPredictor`. Partials always come from heuristics.
(The v0.1 rotation-only analyzer was removed in the v0.3 clean-up. Its numbers stay in the
evaluation history below.)

### Is it a jump? (v0.2)

v0.1 called a trick whenever the body rotated fast. On real footage, noisy 2D poses, left/right
label swaps and shadows made it fire about 11 times per minute. v0.2 decides air from physics:
- **Camera stabilisation** (`features/camera.py`): similarity transform per frame from background
  corners, with the skier boxes masked out. Steps are clamped (scale 0.9 to 1.1, rotation 5° or less) and
  **accumulated only inside short analysis windows**. Chaining over a whole shot drifts badly (scale
  collapses), which was a real bug.
- **Ballistic score** (`phases.ballistic_score`): a 0.4 s sliding quadratic fit to the stabilised hip
  height. The fitted acceleration is compared with g in pixels: 9.81 × body scale (`px_per_metre`,
  robust to bad poses). Slow-motion edits give a partial score down to about 0.12 g.
- **Rotation trigger:** an inversion of at least 0.15 s, or 450° or more of clean rotation within 1.2 s. Ground
  spins (butters) and turning around stay below it.
- **Pose hygiene** (`features/kinematics.py`): skeletons under 60 px or with low confidence don't
  count for rotation. Per-frame heading steps over 45° are dropped (left/right swaps). A conservative
  left/right un-swap runs first.
- **Gate:** `Prediction.jump_prob` must reach `events.JUMP_THRESHOLD` (0.6). For the model it is
  sqrt(model `is_jump` × physics score), so a model trained on synthetic data can't call a jump
  that the trajectory says never happened.

### "Jump, trick unclear"

A jump is always called, but the **trick name** is shown only when the predictor is sure enough
(`Prediction.certain`: `confidence >= unsure_below`). Otherwise the call's `name` is `"Jump"`
(`types.UNSURE_NAME`). `guess` always carries the best-guess trick, and `components`/`probs` keep
the guess. The dashboard shows "Trick unclear. Best guess: …" with the parts greyed out. The `calls` table
stores `certain` and `guess` (DB columns added by migration).

The thresholds are calibrated on fresh synthetic tricks:
- **Model:** `model_predictor.UNSURE_BELOW = 0.7`. Calls at or above it were right 81% of the time; below it, about 33%.
- **Heuristic:** `heuristics.UNSURE_BELOW = 0.75`. Its confidence barely tracks correctness, so it almost never names a trick.

**Re-calibrate after every retrain** (sweep the threshold against accuracy on `generate()` clips).
On real footage today, nearly every jump is "trick unclear" (0 confidently wrong names, against 6 of 6
wrong before). That's expected until the model is trained on real labelled tricks. `eval-video`
reports `unsure` and `confidently-wrong` per video.

Known hard case: **rail/box jibs**. The pop onto a feature is real, short flight. Physics alone
can't fully separate it from a small jump, so the `is_jump` head is trained on synthetic jib
negatives (`synth.skier.generate_negative("rail")`). More real labelled jibs are the fix.

### Key design decision: predict components, not names

Trick names are combinatorial, so one class per name would never have enough data. The model has one head per
component in `taxonomy.HEADS`: `takeoff, axis, inversions, spin, direction, grab, landing`.
`compose_name()` builds the call and `parse_call()` reads spoken calls back into components (this
is how transcripts become labels). **`taxonomy.py` is the contract.** Changing a vocabulary
changes model output shapes. Retrain afterwards; `OnnxPredictor` refuses mismatched models.

### Naming convention (configurable in `taxonomy.NAMING`)

- Grabbed tricks use short spin numbers: `Japan 3`, `Double Cork 10 Mute`. Ungrabbed ones use full degrees: `360`, `Double Cork 1080`.
- Flat spins: `<Grab> <spin>`. Off-axis: `[Double|Triple] <Cork|Bio|Rodeo|Misty> <spin> [Grab]`. Flips: `[Grab] [Double] Backflip`.
- `Switch` prefix = switch takeoff.
- Landing: landing stance follows from takeoff plus spin parity (180/540/900 flip it). With `landing_suffix`, a forward takeoff that lands switch gets a `Switch` suffix (`Japan 5 Switch`).
- If the predicted landing contradicts spin parity (the user's own example, "Japan 3 Switch"), the name keeps the suffix and the call gets the flag `landing_mismatch`. The dashboard shows it as "worth a second look".
- Direction (left/right) is predicted but left out of names by default (`include_direction`).

### Known taxonomy gaps (why most SLVSH labels can't be used yet)

`taxonomy.check_label(text)` lists what `parse_call` would silently change in a written label, and
`studio validate` rejects such rows. Run on the SLVSH game above, only ~4 of 21 distinct labels map
cleanly. The gaps:
- **No "unknown".** Every head except direction has a default, so "double 1080" (axis not given)
  becomes a cork and a missing grab becomes "none".
- **One grab only.** "Tail tap flat 5 mute" (tap + grab) can't be stored.
- **No modifiers:** tail tap, nose drag, head down, tips down, mork, lead/same-hand variations
  (lead Liu Kang, same nose), blender, swerve.
- **Jumps only.** Butters (nosebutter 540), rails and gap labels have no representation.
- **Spins are multiples of 180.** Cork 450-style off-axis tricks become spin 0.
- **One trick per clip.** Lines are not modelled.
Fixing this means nullable heads, a grab list, a modifier list and a feature type. That changes model
output shapes, the synthetic generator and joint decoding, so it's its own piece of work.

## Data and licensing policy (do not weaken)

- **Only footage we are allowed to use**: Creative Commons Attribution videos, the user's own
  footage, or footage the user has permission for. Do **not** add scrapers for SLVSH or other
  copyrighted channels. SLVSH agreed by email (Dec 2026) to clips being used for this personal
  project. That covers personal, noncommercial use only: SLVSH clips enter only through
  the studio, with `permission.json` filled in from that email. Nothing public or commercial. The user's rule: *use nothing copyrighted; leave copyrighted things in the
  repo alone*. CC BY videos are allowed because their licence permits reuse with credit (the user
  confirmed this).
- **`data/do_not_use.txt`** lists footage we have no rights to, one entry per line (`#` comments):
  a video id, or `sha256:<hex>`, a content fingerprint that also catches re-uploads and renamed
  copies, which get new ids.
  - `Store.blocked_ids()` resolves both kinds. Videos, clips, calls and thumbnails of blocked
    videos are hidden from every API and CLI path, and an upload matching a blocked fingerprint
    is refused (HTTP 451) and not kept.
  - Files and DB rows are left untouched.
  - Currently listed: `svancer_steamboat_2021.mp4` (third-party competition footage), by id and by
    fingerprint. It was uploaded twice; the second copy, `aa92b56e4249`, is caught by the fingerprint.
  - A copy of the list sits in the project root (`do_not_use.txt`). The Colab notebook copies it into the
    Drive data folder, so blocked footage is skipped there too.
  - Uploads default to licence "own". If one turns out not to be, add it to this list rather than
    deleting it.
- `ingest/cc_youtube.py` checks every video's license metadata **before** downloading and skips
  anything not CC BY. Each video's attribution is stored in the DB and written to
  `data/ATTRIBUTION.md`. Keep that file with any footage or dataset you share.
- `data/` and `models/` are git-ignored. Never commit footage.
- No public CC-licensed freeski *trick* dataset existed when this was built (checked Dec 2026).
  Related sets: SkiTB (freestyle tracking, CC BY-NC annotations) and Ski 2DPose (alpine poses).
  Neither has trick labels.

### One trick per clip (v0.3)
Every clip must hold **exactly one jump**:
- **`labeling/split.py`.** `split-video` (also the player's "Make one-trick clips" button) turns each
  call into a clip about 1 s either side of the flight. Each clip is clamped so it never reaches into a
  neighbouring jump (it stops at the midpoint) or crosses a shot cut. Then it's **verified**:
  `count_jumps` re-runs the scene on that range alone and must find exactly 1.
- **`check-clips [--fix]`.** 2+ jumps means rejected, a definite mix. 0 jumps means flagged for a
  person: the detector misses fast pans and slow-motion, and a real jump shouldn't be thrown away.
  Manual clips get a warning on save when the count isn't 1.

### Labels from spoken calls (v0.3)
- **`taxonomy.find_calls(words)`** finds trick phrases inside speech ("I'm gonna try a switch dub
  nine japan"):
  - word-timestamp input
  - merges split number phrases ("three sixty")
  - up to 2 filler words inside a call; a pause over 1 s ends it
  - a bare number ("a nine") counts only right after a trigger word ("gonna do a nine"), so
    "the top 12 men" is not a call
- **`labeling/autolabel.link_calls`:**
  - Each call links to the first jump starting within 20 s and before the next call.
  - A call within 3 s after a landing is commentary.
  - 0 or 2+ candidate jumps means the call is dropped and listed with its reason.
  - Linked clips are verified to hold one jump and queued with `origin = "spoken"`: `proposed`, or
    `confirmed` with `--trust-calls`.
- **`trickfinder transcribe`** uses subtitles next to the video if present, otherwise faster-whisper
  with word timestamps (`--model large-v3 --device cuda` on Colab).

### Training on Colab (`notebooks/train_colab.ipynb`)
Drive layout: `MyDrive/trickfinder/{trick-finder, videos}`. Data and models persist in
`MyDrive/trickfinder/{data, models}`. Steps, all plain CLI so local and Colab behave the same:
1. `ingest-local --no-copy`
2. `cache-video --device cuda --mode balanced`
3. `transcribe --model large-v3 --device cuda`
4. `autolabel [--trust-calls]`
5. `cut-clips`
6. `train --synthetic 40000 --real --device cuda`

Training details:
- **Validation:** real tricks are validated on **held-out videos** (by clip when there are fewer
  than 3 videos).
- **Sampling:** rare tricks are up-weighted, and real windows are about 30% of draws.
- **Calibration:** `models/train.calibrate` picks the "trick unclear" threshold on the held-out real
  clips (the lowest confidence where kept calls are at least 80% right) and stores it as `unsure_below`
  in the model meta. `OnnxPredictor` reads it from there, falling back to 0.7.
- **Test runs:** use `train --out <scratch folder>` so they can't overwrite `models/`.

### Training studio: licensed, annotated clips (`backend/trickfinder/studio/`)
A standard ML pipeline for footage used **with written permission** (built with SLVSH clips in
mind). The studio is tested only on a synthetic dataset. A 44-clip set from one SLVSH game
(Svancer vs Koivisto) was prepared **outside this repo** (Google Drive, labels read from the game
graphics with ChatGPT, every row `review_required`). It has not been through the studio.
- **Project:** `datasets/<name>/` (git-ignored, separate from `data/`, never shown in the dashboard)
  holds `permission.json`, `config.json`, `manifest.csv` and/or `clips/<Trick name>/…` (video files
  or pose `.npz`), `work/` (stage outputs) and `runs/<id>/` (one per training run).
- **Permission gate** (`studio/project.require_permission`). Every stage refuses to run unless
  `permission.json` has `granted: true`, an owner, the grantor, a date, a reference, an unexpired
  `expires`, and the scope for that stage:
  - training: validate, features, split, train, export
  - evaluation: evaluate
  - deployment: `export --install` into `models/`

  Models carry `provenance` and `commercial_use` in their meta, and the app header warns when a
  model is non-commercial. Don't weaken this gate.
- **Stages** (`trickfinder studio …`):
  1. `init`
  2. `validate`: labels parse, files exist, duplicates, class counts, 2+ jumps in a clip
  3. `features`: poses → athlete → air window → 64-frame `window` + 22 named `summary` features
     (`work/summary.csv`), plus mirrored copies for augmentation
  4. `split`: grouped by video (or rider/event), stratified, frozen in `work/splits.json`
  5. `train --model baseline|transformer`: baseline = per-head HistGradientBoosting on the summary
     features; transformer = app model, optional `train.init` checkpoint and `train.synthetic_mix`;
     selected on val only
  6. `evaluate --split val|test`: per-head and exact-name accuracy, top-3, spin within ±180°,
     confusion matrices, per-trick table, mistakes, "trick unclear" threshold fitted on val →
     `report_<split>.html`
  7. `export [--install]`
- **Colab:** `notebooks/studio_colab.ipynb` (GPU) runs the same commands.
- **Tests:** `backend/tests/test_studio.py` covers the gate and the full pipeline on 42 synthetic clips.

### Labelling flow

1. `trickfinder ingest-cc --query "..." [--dry-run]` or `trickfinder ingest-local <files>`
2. `trickfinder cache-video`, then either:
   - `trickfinder transcribe` and `trickfinder autolabel [--trust-calls]`, which link each spoken call
     to the jump after it, or
   - the player's **Make one-trick clips** (`split-video`), where the model's call is the proposed label.
3. Dashboard → Label: confirm or fix each clip. Only `confirmed` clips are used for training.
4. `trickfinder check-clips [--fix]`: every clip must hold exactly one jump.
5. Dashboard → Label → **New clip** (manual labelling, for footage without spoken calls): pick a
   video, mark start (`I`) a little before takeoff and landing (`O`) just after touchdown, set the
   components, save. Keys: `K` play/pause, `,` `.` step one frame, Shift for 10. Saved straight
   as `confirmed` (`origin = "manual"`, max 30 s) via `POST /api/clips`. Grey marks on the scrub
   bar show tricks already labelled in that video. Landing defaults to "Auto" (from spin parity);
   set it explicitly only when the skier actually lands differently.

6. `trickfinder cut-clips` (ffmpeg from PATH or the `imageio-ffmpeg` package): writes each
   non-rejected clip to `data/clips/<clip id>.mp4` (exact-frame H.264 cut, no audio) plus
   `data/clips/index.csv` (trick name, status, source video, times, note, attribution). The DB
   keeps start/end in the source video as provenance; the Label queue plays the cut file when
   one exists. Re-run with `--overwrite` if a clip's start/end changes.

Clips with `origin = "visual"` were labelled by an AI agent reading frame strips, not by a person.
They sit in the queue as `proposed`, each with a confidence note. Spin counts and grab types read
from stills are unreliable, so a person must confirm or fix them before they count as training data.

After labelling, `trickfinder train --real --init models/trick_temporal.pt` fine-tunes. It reads
each clip's athlete from the video cache, so `cache-video` must have run for that video.
Use third-person footage: a helmet/POV camera makes the tracker follow the rider's shadow.

## Evaluation (`trickfinder eval-video`)

`trickfinder cache-video` stores every frame's detections, poses (4 largest people), camera step and
cut flag in `data/cache/<video>.npz` (about 3–5 min per video on CPU). `eval-video` then replays caches
through `SceneRunner` in seconds and scores against `data/eval/events.json`:
- false calls per minute of non-trick footage
- jump recall
- one-call rate
- exact-name accuracy

Ground truth rules: `jumps` with a trick name are required; `trick: null` = a real jump that is
incomplete or unnamed (a call there is neither required nor false); `ignore` = ambiguous stretches.
The ground truth was made by an AI agent skimming frames, and then corrected after reviewing false calls
(7 missed jumps were added). It still needs a human pass. **Never tune thresholds on eval
videos.** Real negatives for training come only from videos *not* in `events.json`
(`models/dataset.real_set`).

## Synthetic skier

`synth/skier.py` poses a 3D stick skier, spins and flips it through a parabolic air with grabs, and
projects it through a random camera (side-on mostly, pans 60% of the time). Noise, joint dropout,
left/right label swaps and unreliable face points when the skier faces away are all simulated.
Every clip is perfectly labelled and reports its camera motion (`clip.cam` accumulated,
`clip.steps` per frame), like `CameraMotion` would. `generate_negative(kind)` makes non-jumps:
ride, carve, stand (incl. turning around), butter (ground spin), rail/box jib (real 0.25–0.45 s
pop, straight slide, drop off), and physically grounded rollers. Uses:
- unit tests for the heuristic and phase detection
- pretraining the temporal model (`trickfinder train --synthetic N`)

Synthetic accuracy does **not** mean real-world accuracy. Fine-tune with real confirmed clips.

## Model

`models/temporal.py`: 4-layer pre-norm transformer (d=128) over 64 resampled frames of
`features.kinematics.model_features`:
- Halpe-26 coords normalised by the hip and a body-scale estimate
- joint confidences
- heading/torso angle sin/cos/rates
- hand-to-foot distance
- **stabilised** velocity and vertical acceleration in g
- pose reliability

Attention pooling, then one linear head per component **plus `is_jump`**. Negatives supervise only
`is_jump`. Decoding is **joint** (`model_predictor.joint_decode`): the best of the 600 valid
(takeoff, axis, inversions, spin, landing) combinations by summed log-prob. A landing-parity
mismatch is allowed but costs log(0.15). The meta JSON carries `version` (now 2). Window = detected air ±(0.4 s before,
0.3 s after); see `models/window.py`, shared by training and inference.
Training: `models/train.py` (CE per head, ignore_index for unknown direction, real clips
oversampled to ~30% of draws, mirror augmentation for real clips) exports
`models/trick_temporal.{onnx,json,pt}`. `notebooks/train_colab.ipynb` runs the same on a GPU.

### Heuristic notes (`inference/heuristics.py`)

- Heading = atan2(forward, sideways), with both measured *perpendicular to the torso* in the image, so
  flips don't read as spins. Unwrapped heading change = spin. Good on flat spins.
- While inverted the heading can't be read, so corks come out short. It adds 360° per inversion.
  Rough on purpose; the model is the real path.
- Grabs: a wrist within 0.15 m (body-scaled) of a foot/ski point for ≥ 0.2 s. The grab type comes from
  same-side vs cross-body hand and the position along the foot axis.
- Takeoff stance needs image-space travel direction. With a panning camera it defaults to forward
  at low confidence.

## Commands

```powershell
# backend (Python 3.10+)
python -m venv .venv; .\.venv\Scripts\pip install -e .[dev,ingest]
.\.venv\Scripts\python -m pytest                     # all tests
.\.venv\Scripts\python -m trickfinder serve          # API on :8000
.\.venv\Scripts\python -m trickfinder train --synthetic 16000 --epochs 25   # needs .[train]
.\.venv\Scripts\python -m trickfinder eval-synthetic --n 300   # full event path incl. negatives
.\.venv\Scripts\python -m trickfinder cache-video                # once per video (slow)
.\.venv\Scripts\python -m trickfinder eval-video                 # real footage vs ground truth
.\.venv\Scripts\python -m trickfinder split-video [--video ID]    # one-trick clips from analysed videos
.\.venv\Scripts\python -m trickfinder check-clips [--fix]         # every clip = exactly one jump
.\.venv\Scripts\python -m trickfinder transcribe; .\.venv\Scripts\python -m trickfinder autolabel

# dashboard
npm --prefix web install; npm --prefix web run dev   # http://localhost:5173 (proxies /api, /ws)
```

The first real-video session downloads RTMPose/YOLOX ONNX weights (~30 MB) from OpenMMLab and
caches them.

## Conventions

- Python: type hints, numpy-first, no torch import on the serving path (inference uses onnxruntime).
- Frontend: React + TypeScript, plain CSS in `web/src/styles.css`. Design tokens are at the top of that file.
  Visual language: snow surfaces, slate ink, one glacier-blue accent (`--accent`). Faint contour
  lines in the top bar are the only decoration. No gradients, glows or emoji.
- Keep `AGENTS.md` updated when you change the taxonomy, API, data policy or commands.
- CI (`.github/workflows/ci.yml`) runs `pytest` (backend + slvsh-analytics, CPU torch) and the web build on every PR. The repo is public: never commit footage, models or SLVSH-derived data.

## Roadmap

1. Collect and label real footage: CC ingest + own footage → confirm ~300+ clips → fine-tune.
2. Ski keypoints: the 2D pose model has no skis. Add a small ski-tip/tail detector so grab types
   (japan vs mute, tail vs blunt) stop depending on foot-axis extrapolation.
3. 3D lifting (e.g. MotionBERT-style) for corks and direction, which 2D can't resolve.
4. Camera-motion compensation (background optical flow) for takeoff stance and air detection on panning shots.
5. Real labelled data via the Colab spoken-call pipeline. Trick naming on real footage only becomes
   usable with a few hundred real clips; until then most real calls read "Jump, trick unclear".
6. Taxonomy v2: unknown values, grab and modifier lists, feature type (see Known taxonomy gaps).
