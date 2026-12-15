# Trick Finder

Names freeski tricks from video automatically, as they happen, for broadcasters and event
companies. It finds the skier who jumps and follows them, reads the trick in the air, and about a
second after landing puts the trick name up as a lower-third graphic at the bottom of the video.
Riding, standing around and rail hits are ignored, and each jump gets exactly one call. When the
model isn't sure which trick it was, the graphic says **Jump** and shows its best guess underneath.

See [AGENTS.md](AGENTS.md) for architecture, naming rules, data policy and the roadmap.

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
- **Videos:** upload a recorded video and press **Analyse**. When it's done you can scrub, change
  speed, jump between tricks (`J` / `L`), step frames (`,` / `.`), and click a skier to follow only
  them. **Make one-trick clips** sends each jump to the Label queue as its own clip.
- **Live:** a camera, an RTSP/HTTP stream, or the **Demo skier** (no footage needed). Tick **Record**
  to save a live feed so you can scrub it later.
- **Run sheet:** every call. **Label:** confirm or fix clips, which become training data.

## Training on your own videos (Google Colab, GPU)

Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab and follow it:
1. Put the project folder and your long ski videos in Google Drive.
2. The notebook finds every jump.
3. It reads the spoken trick calls ("switch dub nine japan").
4. It links each call to the jump that follows, cuts one-trick clips, trains, and saves the model to Drive.
5. Copy the model files into `models/` to use them in the app.

## Footage rules

Only footage you own, have permission for, or that is Creative Commons Attribution (downloaded with
`trickfinder ingest-cc`, which checks the licence and records attribution in `data/ATTRIBUTION.md`).
To keep a stored video from ever being used, add its id to `data/do_not_use.txt`.

## Training studio (licensed, annotated clips)

For footage you have **written permission** to use (for example, if SLVSH agrees), there's a
standard ML pipeline: validate, feature engineering, grouped train/val/test split, baseline and
transformer training, evaluation reports, and export to the app.

```powershell
.\.venv\Scripts\python -m trickfinder studio init slvsh --source "SLVSH"
```

Then fill in `datasets\slvsh\permission.json` from the owner's reply, put clips in
`datasets\slvsh\clips\<Trick name>\`, and run `studio validate`, `studio features`, `studio split`,
`studio train`, `studio evaluate` and `studio export` in order. Nothing runs until the permission
record is filled in. On a GPU, use [notebooks/studio_colab.ipynb](notebooks/studio_colab.ipynb).
