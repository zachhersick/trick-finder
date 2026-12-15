import { useCallback, useEffect, useRef, useState } from "react";
import { api, fmtTime, videoUrl, type Clip, type Components, type Taxonomy, type Video } from "../api";
import { titleCase } from "../components/CallPanel";

type Filter = "proposed" | "confirmed" | "rejected";
const FILTERS: { key: Filter; label: string }[] = [
  { key: "proposed", label: "To review" },
  { key: "confirmed", label: "Confirmed" },
  { key: "rejected", label: "Rejected" },
];
const BLANK: Components = {
  takeoff: "forward", axis: "flat", inversions: 0, spin: 360, direction: "unknown",
  grab: "none", landing: null, flags: [],
};

export function LabelView({ refreshKey }: { refreshKey: number }) {
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [mode, setMode] = useState<"queue" | "new">("queue");
  const [filter, setFilter] = useState<Filter>("proposed");
  const [clips, setClips] = useState<Clip[]>([]);
  const [sel, setSel] = useState<Clip | null>(null);

  const load = useCallback(() => {
    api.clips(filter).then((cs) => {
      setClips(cs);
      setSel((s) => cs.find((c) => c.id === s?.id) ?? cs[0] ?? null);
    });
  }, [filter]);

  useEffect(() => { api.taxonomy().then(setTax); }, []);
  useEffect(load, [load, refreshKey]);

  return (
    <div className="page label-page">
      <header className="page-head">
        <div>
          <h1>{mode === "new" ? "Label a trick" : "Label queue"}</h1>
          <p className="muted">
            {mode === "new"
              ? "Mark where the trick starts and lands, set what it was, and save. Saved clips are training data."
              : "Confirm or fix proposed labels. Confirmed clips become training data."}
          </p>
        </div>
        <div className="head-actions">
          {mode === "queue" && (
            <div className="segmented">
              {FILTERS.map((f) => (
                <button key={f.key} className={filter === f.key ? "on" : ""} onClick={() => setFilter(f.key)}>{f.label}</button>
              ))}
            </div>
          )}
          {mode === "queue" ? (
            <button className="btn primary" onClick={() => setMode("new")}>New clip</button>
          ) : (
            <button className="btn" onClick={() => { setMode("queue"); load(); }}>Back to queue</button>
          )}
        </div>
      </header>

      {mode === "new" ? (
        tax && <NewClip tax={tax} />
      ) : (
        <div className="label-grid">
          <ul className="clip-list">
            {clips.length === 0 && (
              <li className="empty small">
                Nothing here. Use <strong>New clip</strong> to label a trick by hand, run transcript
                auto-labelling (<code>trickfinder autolabel</code>), or send a call from the Run sheet.
              </li>
            )}
            {clips.map((c) => (
              <li key={c.id}>
                <button className={sel?.id === c.id ? "on" : ""} onClick={() => setSel(c)}>
                  <span className="name">{c.name ?? "Unlabelled"}</span>
                  <span className="muted small num">{fmtTime(c.start)}–{fmtTime(c.end)} · {c.origin}</span>
                </button>
              </li>
            ))}
          </ul>
          {sel && tax ? <Editor key={sel.id} clip={sel} tax={tax} onSaved={load} /> : <div />}
        </div>
      )}
    </div>
  );
}

/** Composed trick name (and derived landing) for a set of components, from the API. */
function useComposed(c: Components) {
  const [res, setRes] = useState<{ name: string; landing: string | null }>({ name: "", landing: null });
  useEffect(() => {
    let live = true;
    api.compose(c).then((r) => live && setRes({ name: r.name, landing: r.components.landing }));
    return () => { live = false; };
  }, [c]);
  return res;
}

function ComponentFields({ tax, value, onChange, derivedLanding }: {
  tax: Taxonomy; value: Components; onChange: (c: Components) => void; derivedLanding: string | null;
}) {
  const set = (k: keyof Components) => (e: React.ChangeEvent<HTMLSelectElement>) => {
    const raw = e.target.value;
    const v = k === "spin" || k === "inversions" ? Number(raw) : k === "landing" && raw === "" ? null : raw;
    onChange({ ...value, [k]: v });
  };
  const field = (k: keyof Components, label: string, fmt: (v: string | number) => string = (v) => titleCase(String(v))) => (
    <label className="field">
      <span>{label}</span>
      <select value={String(value[k] ?? "")} onChange={set(k)}>
        {k === "landing" && <option value="">Auto: {titleCase(derivedLanding ?? "forward")}</option>}
        {tax.heads[k].map((v) => <option key={String(v)} value={String(v)}>{fmt(v)}</option>)}
      </select>
    </label>
  );
  return (
    <div className="fields">
      {field("takeoff", "Takeoff")}
      {field("axis", "Axis")}
      {field("inversions", "Inversions", (v) => String(v))}
      {field("spin", "Spin", (v) => `${v}°`)}
      {field("grab", "Grab")}
      {field("direction", "Direction")}
      {field("landing", "Landing")}
    </div>
  );
}

function Editor({ clip, tax, onSaved }: { clip: Clip; tax: Taxonomy; onSaved: () => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [c, setC] = useState<Components>(clip.components ?? BLANK);
  const composed = useComposed(c);
  const [busy, setBusy] = useState(false);

  // Loop the clip window (only needed when playing the full source video).
  useEffect(() => {
    const v = video.current;
    if (!v || clip.file) return;
    const onTime = () => { if (v.currentTime > clip.end || v.currentTime < clip.start - 0.05) v.currentTime = clip.start; };
    const onMeta = () => { v.currentTime = clip.start; };
    v.addEventListener("timeupdate", onTime);
    v.addEventListener("loadedmetadata", onMeta);
    return () => { v.removeEventListener("timeupdate", onTime); v.removeEventListener("loadedmetadata", onMeta); };
  }, [clip]);

  async function save(status: Clip["status"]) {
    setBusy(true);
    await api.updateClip(clip.id, { components: c, status });
    setBusy(false);
    onSaved();
  }

  return (
    <div className="editor">
      <video ref={video} src={clip.file ?? videoUrl(clip.video_id)} controls muted autoPlay playsInline loop={!!clip.file} />
      {clip.transcript && (
        <p className="transcript">{clip.origin === "transcript" ? `“${clip.transcript}”` : clip.transcript}</p>
      )}
      <div className="editor-name">
        <span className="muted small">Label</span>
        <strong>{composed.name}</strong>
      </div>
      <ComponentFields tax={tax} value={c} onChange={setC} derivedLanding={composed.landing} />
      <div className="editor-actions">
        <button className="btn primary" disabled={busy} onClick={() => save("confirmed")}>Confirm label</button>
        <button className="btn ghost" disabled={busy} onClick={() => save("rejected")}>Reject clip</button>
      </div>
    </div>
  );
}

function NewClip({ tax }: { tax: Taxonomy }) {
  const video = useRef<HTMLVideoElement>(null);
  const [videos, setVideos] = useState<Video[]>([]);
  const [vid, setVid] = useState("");
  const [duration, setDuration] = useState(0);
  const [now, setNow] = useState(0);
  const [start, setStart] = useState<number | null>(null);
  const [end, setEnd] = useState<number | null>(null);
  const [looping, setLooping] = useState(false);
  const [c, setC] = useState<Components>(BLANK);
  const composed = useComposed(c);
  const [labelled, setLabelled] = useState<Clip[]>([]);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const current = videos.find((v) => v.id === vid);
  const frame = 1 / (current?.fps && current.fps > 1 ? current.fps : 30);
  const valid = start !== null && end !== null && end > start && end - start <= 30;

  useEffect(() => {
    api.videos().then((vs) => { setVideos(vs); setVid((v) => v || vs[0]?.id || ""); });
  }, []);
  const loadLabelled = useCallback(() => {
    api.clips().then((cs) => setLabelled(cs.filter((x) => x.video_id === vid && x.status !== "rejected")));
  }, [vid]);
  useEffect(() => { loadLabelled(); setStart(null); setEnd(null); setMsg(null); }, [loadLabelled]);

  // Loop between the marks when asked.
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const onTime = () => {
      setNow(v.currentTime);
      if (looping && start !== null && end !== null && (v.currentTime > end || v.currentTime < start - 0.05)) v.currentTime = start;
    };
    v.addEventListener("timeupdate", onTime);
    return () => v.removeEventListener("timeupdate", onTime);
    // `vid` re-keys the <video>, so re-attach to the new element.
  }, [looping, start, end, vid]);

  const seek = (t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, Math.min(duration || t, t));
    setNow(v.currentTime);
  };
  const step = (n: number) => { video.current?.pause(); seek((video.current?.currentTime ?? 0) + n * frame); };
  const markStart = () => { const t = video.current?.currentTime ?? 0; setStart(t); if (end !== null && end <= t) setEnd(null); };
  const markEnd = () => { const t = video.current?.currentTime ?? 0; setEnd(t); if (start !== null && start >= t) setStart(null); };

  // Keyboard: I / O mark, , / . step a frame, K play/pause. Ignored while typing in a field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
      const v = video.current;
      if (!v) return;
      const k = e.key.toLowerCase();
      if (k === "i") markStart();
      else if (k === "o") markEnd();
      // With Shift held, e.key becomes "<" / ">" on US layouts, so check the code too.
      else if (e.code === "Comma" || k === "," || k === "<") step(e.shiftKey ? -10 : -1);
      else if (e.code === "Period" || k === "." || k === ">") step(e.shiftKey ? 10 : 1);
      else if (k === "k") (v.paused ? v.play() : v.pause());
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  async function save() {
    if (!valid || start === null || end === null) return;
    setBusy(true);
    try {
      const r = await api.createClip({ video_id: vid, start, end, components: c });
      setMsg(r.warning
        ? { ok: false, text: `Saved “${r.name}”, but: ${r.warning}` }
        : { ok: true, text: `Saved “${r.name}” at ${fmtTime(start)}–${fmtTime(end)}.` });
      setStart(null); setEnd(null); setLooping(false); setC(BLANK);
      loadLabelled();
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  }

  if (videos.length === 0) {
    return (
      <div className="empty">
        <p>No videos yet.</p>
        <p className="muted small">Upload one in Live (Video file → Upload) or run <code>trickfinder ingest-cc</code>.</p>
      </div>
    );
  }

  const pct = (t: number) => `${(t / (duration || 1)) * 100}%`;
  return (
    <div className="new-clip">
      <div className="new-clip-main">
        <select className="video-pick" value={vid} onChange={(e) => setVid(e.target.value)} aria-label="Video">
          {videos.map((v) => <option key={v.id} value={v.id}>{v.title}</option>)}
        </select>
        <video ref={video} key={vid} src={videoUrl(vid)} controls muted playsInline
          onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)} />

        <div className="scrub" aria-label="Clip range"
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            seek(((e.clientX - r.left) / r.width) * duration);
          }}>
          {labelled.map((x) => (
            <span key={x.id} className="done" style={{ left: pct(x.start), width: pct(x.end - x.start) }} title={x.name} />
          ))}
          {start !== null && (
            <span className="range" style={{ left: pct(start), width: pct((end ?? now) - start > 0 ? (end ?? now) - start : 0) }} />
          )}
          <span className="head" style={{ left: pct(now) }} />
        </div>
        <div className="scrub-scale num muted small">
          <span>{fmtTime(now)}</span>
          <span>{labelled.length} labelled in this video</span>
          <span>{fmtTime(duration)}</span>
        </div>

        <div className="transport">
          <button className="btn small ghost" onClick={() => step(-1)} title="Back one frame (,)">‹ Frame</button>
          <button className="btn small ghost" onClick={() => step(1)} title="Forward one frame (.)">Frame ›</button>
          <span className="sep" />
          <button className="btn small" onClick={markStart}>Mark start <kbd>I</kbd></button>
          <button className="btn small" onClick={markEnd}>Mark landing <kbd>O</kbd></button>
          <button className="btn small ghost" disabled={!valid} onClick={() => { setLooping((l) => !l); if (start !== null) seek(start); video.current?.play(); }}>
            {looping ? "Stop loop" : "Loop clip"}
          </button>
        </div>
        <p className="muted small hint">
          <kbd>K</kbd> play/pause · <kbd>,</kbd> <kbd>.</kbd> step a frame (hold Shift for 10) · start a little before takeoff,
          end just after landing.
        </p>
      </div>

      <aside className="editor new-clip-side">
        <div className="marks num">
          <div><span className="muted small">Start</span><strong>{start === null ? "—" : fmtTime(start)}</strong></div>
          <div><span className="muted small">Landing</span><strong>{end === null ? "—" : fmtTime(end)}</strong></div>
          <div><span className="muted small">Length</span><strong>{valid ? `${(end! - start!).toFixed(1)} s` : "—"}</strong></div>
        </div>
        <div className="editor-name">
          <span className="muted small">Label</span>
          <strong>{composed.name}</strong>
        </div>
        <ComponentFields tax={tax} value={c} onChange={setC} derivedLanding={composed.landing} />
        <div className="editor-actions">
          <button className="btn primary" disabled={!valid || busy} onClick={save}>Save label</button>
          <button className="btn ghost" onClick={() => setC(BLANK)}>Reset</button>
        </div>
        {!valid && start !== null && end !== null && <p className="error small">Landing must come after start, within 30 s.</p>}
        {msg && <p className={msg.ok ? "notice small" : "error small"}>{msg.text}</p>}
      </aside>
    </div>
  );
}
