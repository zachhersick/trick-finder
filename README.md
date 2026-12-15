# Trick Finder

A personal, noncommercial side project: recognise freeski tricks from video by breaking each trick
into its parts (takeoff, axis, inversions, spin, direction, grab, landing) instead of picking from a
fixed list of trick names. It finds the skier who actually jumps, detects the air from physics, and
makes one call per jump just after landing. When it isn't sure, it says **Jump** and shows its best
guess.

**Status:** the pipeline (tracking, pose, air detection, labelling tools, training) is built and
tested on synthetic skiers and a few Creative Commons videos. Naming tricks accurately on real
footage is **not** demonstrated yet: the model has mostly seen synthetic data, so real calls almost
always read "Jump, trick unclear". See [AGENTS.md](AGENTS.md) for architecture, naming rules, data
policy, known taxonomy gaps and the roadmap.

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e .[dev,ingest]
.\.venv\Scripts\python -m trickfinder serve
```

In a second terminal:

```powershell
npm --prefix web install
npm --prefix web run dev
```

Open http://localhost:5173:
- **Videos:** upload a video and press **Analyse**. When it's done you can scrub, change speed,
  jump between tricks (`J` / `L`), step frames (`,` / `.`), and click a skier to follow only them.
  **Make one-trick clips** sends each jump to the Label queue as its own clip.
- **Label:** confirm or fix clips. Only confirmed clips become training data.

## Training on your own videos (Google Colab, GPU)

Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab and follow it:
1. Put this project folder and your long ski videos in Google Drive (`MyDrive/trickfinder/`).
2. The notebook finds every jump.
3. It reads the spoken trick calls ("switch dub nine japan").
4. It links each call to the jump that follows, cuts one-trick clips, trains, and saves the model to Drive.
5. Copy the model files into `models/` to use them in the app.

## Footage rules

Only footage you own, have permission for, or that is Creative Commons Attribution (downloaded with
`trickfinder ingest-cc`, which checks the licence and records attribution in `data/ATTRIBUTION.md`).
To keep a stored video from ever being used, add its id to `data/do_not_use.txt`.

## Training studio (permission-gated clips)

For footage you have **written permission** to use (for example SLVSH clips, for this personal
project only), there's a standard ML pipeline: validate, feature engineering, grouped
train/val/test split, baseline and transformer training, evaluation reports, and export to the app.

```powershell
.\.venv\Scripts\python -m trickfinder studio init slvsh --source "SLVSH"
```

Then fill in `datasets\slvsh\permission.json` from the owner's reply, put clips in
`datasets\slvsh\clips\<Trick name>\` (or list them in `manifest.csv`), and run `studio validate`,
`studio features`, `studio split`, `studio train`, `studio evaluate` and `studio export` in order.
Nothing runs until the permission record is filled in. `studio validate` rejects labels the
taxonomy can't represent exactly (butters, modifiers like nose drag, unstated axes, 450s), rather
than training on a silently changed label. On a GPU, use
[notebooks/studio_colab.ipynb](notebooks/studio_colab.ipynb).
