import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  analysisApi, fmtTime, videoUrl,
  type AnalysisEvent, type AnalysisResult, type AnalysisState, type Video,
} from "../api";
import { axisLabel, titleCase } from "../components/CallPanel";
import { LowerThird } from "../components/LowerThird";
import { drawSkeleton } from "../components/Stage";
import { TrickTimeline } from "../components/TrickTimeline";

const SPEEDS = [0.25, 0.5, 1, 1.5, 2];
const SHOW_S = 3.0;        // lower-third stays this long after the call locks
const STEP = 1 / 30;

/** Index of the analysed frame at or just before time t (binary search). */
function frameAt(ts: number[], t: number): number {
  let lo = 0, hi = ts.length - 1;
  if (hi < 0 || t < ts[0]) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ts[mid] <= t) lo = mid; else hi = mid - 1;
  }
  return lo;
}

export function PlayerView({ video, onAnalysed }: { video: Video; onAnalysed: () => void }) {
  const vid = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<AnalysisState | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(video.duration || 0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [showLT, setShowLT] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [hint, setHint] = useState<string | null>(null);
  const [splitting, setSplitting] = useState(false);
  const [splitMsg, setSplitMsg] = useState<string | null>(null);

  const makeClips = async () => {
    setSplitting(true); setSplitMsg(null);
    try {
      const r = await analysisApi.split(video.id);
      const skipped = r.dropped.length ? ` ${r.dropped.length} skipped (${[...new Set(r.dropped.map((d) => d.reason))].join("; ")}).` : "";
      setSplitMsg(`${r.kept.length} one-trick ${r.kept.length === 1 ? "clip" : "clips"} added to the Label queue.${skipped}`);
    } catch (e) {
      setSplitMsg((e as Error).message);
    } finally {
      setSplitting(false);
    }
  };

  // -- analysis status polling ----------------------------------------------
  const refresh = useCallback(async () => {
    const st = await analysisApi.state(video.id);
    setState(st);
    if (st.status === "done") {
      setResult(await analysisApi.result(video.id));
    }
    return st;
  }, [video.id]);

  useEffect(() => {
    setResult(null); setState(null); setTime(0);
    refresh();
  }, [refresh]);

  useEffect(() => {
    if (!state || !["queued", "caching", "analysing"].includes(state.status)) return;
    const id = setInterval(async () => {
      const st = await refresh();
      if (st.status === "done") onAnalysed();
    }, 1000);
    return () => clearInterval(id);
  }, [state, refresh, onAnalysed]);

  const busy = state && ["queued", "caching", "analysing"].includes(state.status);
  const events = result?.events ?? [];
  const analysedTo = result && result.frames.t.length ? result.frames.t[result.frames.t.length - 1] : 0;

  // -- which trick is on screen ------------------------------------------------
  const active: AnalysisEvent | null = useMemo(() => {
    let best: AnalysisEvent | null = null;
    for (const e of events) {
      const next = events.find((n) => n.t0 > e.t0);
      const end = Math.min(e.lock_t + SHOW_S, next ? next.t0 : Infinity);
      if (time >= e.lock_t && time < end) best = e;
    }
    return best;
  }, [events, time]);
  const airborne = useMemo(() => events.find((e) => time >= e.t0 && time < e.lock_t) ?? null, [events, time]);
  const live = useMemo(() => {
    if (!airborne?.reads?.length) return null;
    let r = null;
    for (const x of airborne.reads) if (x[0] <= time) r = x;
    return r;
  }, [airborne, time]);

  // -- drawing ---------------------------------------------------------------
  const geometry = useCallback(() => {
    const c = canvas.current, w = wrap.current;
    if (!c || !w || !result) return null;
    const W = w.clientWidth, H = w.clientHeight;
    const s = Math.min(W / result.width, H / result.height);
    return { W, H, s, ox: (W - result.width * s) / 2, oy: (H - result.height * s) / 2 };
  }, [result]);

  const draw = useCallback(() => {
    const c = canvas.current, v = vid.current, geo = geometry();
    if (!c || !v) return;
    const dpr = window.devicePixelRatio || 1;
    const W = wrap.current!.clientWidth, H = wrap.current!.clientHeight;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!result || !geo || !showSkeleton) return;
    const i = frameAt(result.frames.t, v.currentTime);
    if (i < 0 || v.currentTime > analysedTo + 0.2) return;
    const { s, ox, oy } = geo;
    const athlete = result.frames.athlete[i];
    g.lineWidth = 1;
    for (const [id, x1, y1, x2, y2] of result.frames.tracks[i] ?? []) {
      if (id === athlete) continue;
      g.strokeStyle = "rgba(255,255,255,0.35)";
      g.strokeRect(ox + x1 * s, oy + y1 * s, (x2 - x1) * s, (y2 - y1) * s);
    }
    const box = result.frames.box[i];
    if (box) {
      g.lineWidth = 2;
      g.strokeStyle = airborne ? "#8CC4EC" : "rgba(255,255,255,0.9)";
      g.strokeRect(ox + box[0] * s, oy + box[1] * s, (box[2] - box[0]) * s, (box[3] - box[1]) * s);
    }
    const pose = result.frames.pose[i];
    if (pose) {
      const scaled = pose.map(([x, y, c100]) => [ox + x * s, oy + y * s, c100 / 100]);
      drawSkeleton(g, scaled, !!airborne, W);
    }
  }, [result, geometry, analysedTo, airborne, showSkeleton]);

  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const v = vid.current;
      if (v) setTime(v.currentTime);
      draw();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [draw]);

  // -- controls ----------------------------------------------------------------
  const seek = (t: number) => { const v = vid.current; if (v) v.currentTime = Math.min(Math.max(t, 0), duration || t); };
  const toggle = () => { const v = vid.current; if (!v) return; if (v.paused) v.play(); else v.pause(); };
  const step = (n: number) => { const v = vid.current; if (!v) return; v.pause(); seek(v.currentTime + n * STEP); };
  const jumpTrick = (dir: 1 | -1) => {
    const t = vid.current?.currentTime ?? 0;
    const list = dir > 0 ? events.filter((e) => e.t0 - 1 > t + 0.05) : events.filter((e) => e.t0 - 1 < t - 0.3).reverse();
    if (list[0]) seek(Math.max(0, list[0].t0 - 1));
  };
  useEffect(() => { if (vid.current) vid.current.playbackRate = speed; }, [speed]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(tag) || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === " " || k === "k") toggle();
      else if (e.code === "Comma" || k === ",") step(-1);
      else if (e.code === "Period" || k === ".") step(1);
      else if (k === "arrowleft") seek((vid.current?.currentTime ?? 0) - 5);
      else if (k === "arrowright") seek((vid.current?.currentTime ?? 0) + 5);
      else if (k === "j") jumpTrick(-1);
      else if (k === "l") jumpTrick(1);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // Click a person to follow them; click elsewhere to play/pause.
  const onStageClick = async (e: React.MouseEvent) => {
    const geo = geometry(), v = vid.current;
    if (!geo || !v || !result) { toggle(); return; }
    const r = wrap.current!.getBoundingClientRect();
    const x = (e.clientX - r.left - geo.ox) / geo.s, y = (e.clientY - r.top - geo.oy) / geo.s;
    const i = frameAt(result.frames.t, v.currentTime);
    const hit = (result.frames.tracks[i] ?? []).find(([, x1, y1, x2, y2]) => x >= x1 && x <= x2 && y >= y1 && y <= y2);
    if (!hit) { toggle(); return; }
    v.pause();
    setHint("Following the selected skier. Re-analysing…");
    setState(await analysisApi.athlete(video.id, { t: v.currentTime, x, y }));
  };
  const autoAthlete = async () => {
    setHint("Back to automatic: the skier who jumps. Re-analysing…");
    setState(await analysisApi.athlete(video.id, { clear: true }));
  };
  useEffect(() => { if (state?.status === "done") setHint(null); }, [state?.status]);

  const statusText = !state ? "" :
    state.status === "caching" ? `Finding skiers… ${Math.round(state.progress * 100)}%` :
    state.status === "analysing" ? `Reading jumps… ${Math.round(state.progress * 100)}%` :
    state.status === "queued" ? "Starting analysis…" :
    state.status === "error" ? `Analysis failed: ${state.error}` : "";

  return (
    <div className="player-layout">
      <div className="player-main">
        <div className="player-stage" ref={wrap} onClick={onStageClick}>
          <video
            ref={vid}
            src={videoUrl(video.id)}
            playsInline
            muted
            preload="auto"
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            // rAF drives smooth updates while visible; these keep time right
            // when frames are throttled (background tab) or after a seek.
            onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
            onSeeked={(e) => { setTime(e.currentTarget.currentTime); draw(); }}
          />
          <canvas ref={canvas} />
          {showLT && active && (
            <LowerThird visible name={active.name} guess={active.guess} certain={active.certain}
              confidence={active.confidence} />
          )}
          {state?.status !== "done" && (
            <div className="stage-status">
              {state?.status === "none" ? "Not analysed yet" : statusText}
            </div>
          )}
          {result && time > analysedTo + 0.5 && busy && <div className="stage-status">Analysing ahead…</div>}
          {result?.athlete_lock && <div className="follow-chip">Following selected skier</div>}
        </div>

        <TrickTimeline
          duration={duration}
          time={time}
          analysedTo={state?.status === "done" ? duration : analysedTo}
          markers={events.map((e) => ({ id: e.id, t0: e.t0, t1: e.t1, label: e.certain ? e.name : `Jump (${e.guess}?)`, unsure: !e.certain }))}
          activeId={(active ?? airborne)?.id}
          onSeek={seek}
        />

        <div className="transport">
          <button className="btn small" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
            {playing ? "Pause" : "Play"} <kbd>K</kbd>
          </button>
          <button className="btn small ghost" onClick={() => step(-1)} title="Back one frame (,)">‹ Frame</button>
          <button className="btn small ghost" onClick={() => step(1)} title="Forward one frame (.)">Frame ›</button>
          <button className="btn small ghost" onClick={() => jumpTrick(-1)} title="Previous trick (J)">‹ Trick</button>
          <button className="btn small ghost" onClick={() => jumpTrick(1)} title="Next trick (L)">Trick ›</button>
          <span className="sep" />
          <div className="segmented speed" role="group" aria-label="Playback speed">
            {SPEEDS.map((sp) => (
              <button key={sp} className={speed === sp ? "on" : ""} onClick={() => setSpeed(sp)}>{sp}×</button>
            ))}
          </div>
          <span className="sep" />
          <label className="check"><input type="checkbox" checked={showLT} onChange={(e) => setShowLT(e.target.checked)} /> Lower third</label>
          <label className="check"><input type="checkbox" checked={showSkeleton} onChange={(e) => setShowSkeleton(e.target.checked)} /> Skier overlay</label>
        </div>
        <p className="muted small hint">
          Click a skier to call only their tricks. Click elsewhere to play or pause. <kbd>J</kbd> <kbd>L</kbd> previous and next trick,
          <kbd>,</kbd> <kbd>.</kbd> one frame, arrow keys 5 s.
        </p>
      </div>

      <aside className="player-rail">
        <section className="panel">
          <header className="panel-head">
            <h2>{video.title}</h2>
          </header>
          <div className="analysis-row">
            <span className="muted small">
              {state?.status === "done" && result
                ? `${events.length} ${events.length === 1 ? "trick" : "tricks"} · ${result.rejected} not a jump · ${result.predictor === "model" ? "trained model" : "heuristic"}`
                : statusText || "Not analysed yet"}
            </span>
            {!busy && (
              <button className="btn small" onClick={async () => setState(await analysisApi.start(video.id))}>
                {state?.status === "done" ? "Re-analyse" : "Analyse"}
              </button>
            )}
          </div>
          {busy && <div className="progress"><span style={{ width: `${Math.round((state?.progress ?? 0) * 100)}%` }} /></div>}
          {hint && <p className="notice small">{hint}</p>}
          {result?.athlete_lock && !busy && (
            <button className="btn small ghost" onClick={autoAthlete}>Back to automatic skier</button>
          )}
          {state?.status === "done" && events.length > 0 && (
            <button className="btn small ghost" disabled={splitting} onClick={makeClips}
              title="Cut each jump into its own clip (checked to hold exactly one jump) and add it to the Label queue">
              {splitting ? "Cutting clips…" : "Make one-trick clips"}
            </button>
          )}
          {splitMsg && <p className="notice small">{splitMsg}</p>}
        </section>

        <section className="panel">
          <header className="panel-head"><h2>{airborne ? "In the air" : "Tricks"}</h2></header>
          {airborne && live && (
            <p className="live-read"><span className="num">{Math.round(live[2])}°</span> so far · reading {live[1]}</p>
          )}
          {events.length === 0 ? (
            <p className="muted small">{state?.status === "done" ? "No jumps found in this video." : "Tricks appear here after analysis."}</p>
          ) : (
            <ol className="trick-list">
              {events.map((e) => (
                <li key={e.id}>
                  <button className={(active ?? airborne)?.id === e.id ? "on" : ""} onClick={() => seek(Math.max(0, e.t0 - 1))}>
                    <span className="num muted">{fmtTime(e.t0)}</span>
                    <span className="name">
                      {e.name}
                      {!e.certain && <span className="muted small"> · guess {e.guess}</span>}
                    </span>
                    <span className="parts muted small">
                      {axisLabel(e.components)} · {titleCase(e.components.grab)} · {e.components.spin}°
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </section>
      </aside>
    </div>
  );
}
