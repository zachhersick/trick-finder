"""Labels from spoken trick calls.

The "say it, then do it" format (a rider names the trick on camera, then hits
the jump) labels itself: transcribe the speech with word timestamps, find each
trick call (taxonomy.find_calls), and link it to the one jump that follows
(`link_calls`). Each linked clip is verified to hold exactly one jump.

Transcript sources, in order: subtitles saved next to the video
(<video>.en.vtt), else faster-whisper.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..store import Store


def _ts(s: str) -> float:
    """'01:02:03.500' or '02:03.500' -> seconds."""
    parts = s.replace(",", ".").split(":")
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))


def parse_vtt(text: str) -> list[dict]:
    cues, seen = [], set()
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    for b in blocks:
        m = re.search(r"([\d:.,]+)\s+-->\s+([\d:.,]+)", b)
        if not m:
            continue
        body = b[m.end():].strip()
        body = re.sub(r"<[^>]+>", "", body)          # inline timing tags
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        # Auto captions roll: each cue repeats the previous line. Keep new lines.
        new = [ln for ln in lines if ln not in seen]
        seen.update(lines)
        if new:
            cues.append({"start": _ts(m.group(1)), "end": _ts(m.group(2)), "text": " ".join(new)})
    return cues


TRANSCRIBE_PROMPT = ("Ski trick calls: japan, mute, safety, tail, critical, blunt, octo, nose, truck driver, "
                     "switch, dub cork, double cork, triple cork, bio, rodeo, misty, backflip, "
                     "180, 360, 540, 720, 900, 1080, 1260, 1440, three, five, seven, nine, ten.")


def _transcript_path(store: Store, video_id: str) -> Path:
    return store.dir / "transcripts" / f"{video_id}.json"


def transcribe(video: dict, store: Store, model: str = "small.en", device: str = "auto",
               force: bool = False) -> dict | None:
    """Speech -> {"cues": [...], "words": [{"w","start","end"}]} (cached).

    Uses subtitles saved next to the video if any (word times spread evenly
    over each cue), else faster-whisper with word timestamps."""
    cache = _transcript_path(store, video["id"])
    if cache.exists() and not force:
        data = json.loads(cache.read_text())
        if isinstance(data, dict) and "words" in data:
            return data
    path = Path(video["path"])
    subs = sorted(path.parent.glob(path.stem + "*.vtt"))
    if subs and not force:
        cues = parse_vtt(subs[0].read_text(encoding="utf-8", errors="ignore"))
        words = []
        for c in cues:
            ws = c["text"].split()
            dt = (c["end"] - c["start"]) / max(len(ws), 1)
            words += [{"w": w, "start": c["start"] + k * dt, "end": c["start"] + (k + 1) * dt}
                      for k, w in enumerate(ws)]
        data = {"source": "subtitles", "cues": cues, "words": words}
    else:
        data = _whisper(path, model, device)
        if data is None:
            return None    # not cached, so installing whisper later works
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def _whisper(path: Path, model_name: str = "small.en", device: str = "auto") -> dict | None:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(f"  {path.name}: no subtitles and faster-whisper not installed "
              "(pip install -e .[transcribe]); skipped")
        return None
    compute = "float16" if device == "cuda" else "int8"
    try:
        from faster_whisper import decode_audio
        audio = decode_audio(str(path))
    except Exception:
        print(f"  {path.name}: no audio track, nothing to transcribe")
        return None
    model = WhisperModel(model_name, device=device, compute_type=compute)
    segs, _ = model.transcribe(audio, vad_filter=True, word_timestamps=True,
                               initial_prompt=TRANSCRIBE_PROMPT)
    cues, words = [], []
    for sg in segs:
        cues.append({"start": sg.start, "end": sg.end, "text": sg.text.strip()})
        for w in sg.words or []:
            words.append({"w": w.word.strip(), "start": w.start, "end": w.end})
    return {"source": f"whisper:{model_name}", "cues": cues, "words": words}


# ---------------------------------------------------------------------------
# Spoken call -> the one jump that follows it
# ---------------------------------------------------------------------------
LINK_WINDOW_S = 20.0      # a call refers to a jump starting within this long after it
COMMENTARY_S = 3.0        # calls this soon after a landing are reactions ("nice japan 3!")


def link_calls(video: dict, store: Store, trust: bool = False, dry_run: bool = False) -> dict:
    """Spoken calls (taxonomy.find_calls) linked to detected jumps.

    Each call links to the first jump that starts within LINK_WINDOW_S after
    it and before the next call. Calls right after a landing are commentary.
    A call with no jump, or with 2+ candidate jumps, is dropped (and listed).
    Linked clips are verified to hold exactly one jump, then queued with the
    spoken trick as the label: `proposed`, or `confirmed` with `trust`.
    """
    from ..analysis.jobs import analyse, load_result
    from ..taxonomy import TrickComponents, compose_name, find_calls
    from .cut import cut_clip
    from .split import _load, clip_range, count_jumps

    data = transcribe(video, store)
    report = {"video": video["id"], "linked": [], "dropped": []}
    if not data:
        report["dropped"].append({"reason": "no transcript"})
        return report
    calls = find_calls(data["words"])
    result = load_result(store, video["id"]) or analyse(video["id"], store)
    jumps = sorted(result["events"], key=lambda e: e["t0"])
    cache = _load(store, video["id"])
    fps, _, _, t, obs = cache
    cuts = [float(t[i]) for i, o in enumerate(obs) if o.cut]

    live = []
    for c in calls:
        if any(j["t1"] <= c["start"] <= j["t1"] + COMMENTARY_S for j in jumps):
            report["dropped"].append({"call": c["text"], "at": round(c["start"], 1), "reason": "commentary after a landing"})
        else:
            live.append(c)
    used = set()
    for k, c in enumerate(live):
        limit = min(c["end"] + LINK_WINDOW_S, live[k + 1]["start"] if k + 1 < len(live) else 1e9)
        cand = [i for i, j in enumerate(jumps) if c["end"] <= j["t0"] < limit and i not in used]
        name = compose_name(TrickComponents.from_dict(c["components"]))
        if len(cand) != 1:
            report["dropped"].append({"call": c["text"], "at": round(c["start"], 1), "trick": name,
                                      "reason": "no jump after the call" if not cand else f"{len(cand)} jumps before the next call"})
            continue
        i = cand[0]
        s, e = clip_range(jumps, i, cuts, fps)
        if e - s < 1.0 or len(count_jumps(store, video["id"], s, e, cache=cache)) != 1:
            report["dropped"].append({"call": c["text"], "at": round(c["start"], 1), "trick": name,
                                      "reason": "clip around the jump is not exactly one jump"})
            continue
        used.add(i)
        note = f'Spoken call "{c["text"]}" at {c["start"]:.1f}s, linked to the next jump.'
        entry = {"call": c["text"], "at": round(c["start"], 1), "trick": name,
                 "clip": [round(s, 2), round(e, 2)], "model_guess": jumps[i]["guess"]}
        if not dry_run:
            cid = store.add_clip(video["id"], s, e, c["components"], transcript=note, origin="spoken",
                                 status="confirmed" if trust else "proposed")
            cut_clip(store, next(x for x in store.clips() if x["id"] == cid))
            entry["clip_id"] = cid
        report["linked"].append(entry)
    return report
