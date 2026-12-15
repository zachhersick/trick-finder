import { useEffect, useRef, useState } from "react";
import { fmtTime, isUnsure, type CallEvent } from "../api";
import { LowerThird } from "../components/LowerThird";
import { CallPanel } from "../components/CallPanel";
import { Stage, type StageHandle } from "../components/Stage";
import { inFlight, useSession, type Source } from "../useSession";

type Kind = Source["kind"];
// Recorded files live in the Videos tab (scrubbable player). Live is for feeds.
const KINDS: { kind: Kind; label: string }[] = [
  { kind: "url", label: "Stream URL" },
  { kind: "webcam", label: "Camera" },
  { kind: "synthetic", label: "Demo skier" },
];

export function LiveView({ onCall }: { onCall: () => void }) {
  const stage = useRef<StageHandle>(null);
  const { state, start, stop, select, unlock } = useSession((f) => stage.current?.draw(f));
  const [kind, setKind] = useState<Kind>("synthetic");
  const [url, setUrl] = useState("");
  const [camIndex, setCamIndex] = useState(0);
  const [record, setRecord] = useState(true);
  const [demoCalls, setDemoCalls] = useState("japan three, switch seven mute, dub ten tail");
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    if (state.call) onCall();
  }, [state.call, onCall]);
  // Lower third: the last call, for a few seconds after it lands.
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(id);
  }, []);
  const ltVisible = !!state.call && state.callAt != null && now - state.callAt < 3000;

  function source(): Source | null {
    if (kind === "url") return url.trim() ? { kind, url: url.trim(), record } : null;
    if (kind === "webcam") return { kind, index: camIndex, record };
    return { kind: "synthetic", calls: demoCalls.split(",").map((s) => s.trim()).filter(Boolean) };
  }
  const src = source();

  return (
    <div className="live">
      <div className="live-main">
        <div className="source-bar">
          <div className="segmented" role="tablist" aria-label="Source">
            {KINDS.map((k) => (
              <button key={k.kind} role="tab" aria-selected={kind === k.kind}
                className={kind === k.kind ? "on" : ""} onClick={() => setKind(k.kind)} disabled={state.running}>
                {k.label}
              </button>
            ))}
          </div>

          <div className="source-input">
            {kind === "url" && (
              <input type="text" placeholder="rtsp://camera.local/stream or https://…/clip.mp4"
                value={url} onChange={(e) => setUrl(e.target.value)} disabled={state.running} />
            )}
            {kind === "webcam" && (
              <select value={camIndex} onChange={(e) => setCamIndex(Number(e.target.value))} disabled={state.running}>
                {[0, 1, 2].map((i) => <option key={i} value={i}>Camera {i + 1}</option>)}
              </select>
            )}
            {kind === "synthetic" && (
              <input type="text" value={demoCalls} onChange={(e) => setDemoCalls(e.target.value)}
                disabled={state.running} aria-label="Tricks for the demo skier, comma separated" />
            )}
            {kind !== "synthetic" && (
              <label className="check" title="Save the feed so it can be scrubbed in Videos afterwards">
                <input type="checkbox" checked={record} disabled={state.running} onChange={(e) => setRecord(e.target.checked)} /> Record
              </label>
            )}
          </div>

          {state.running ? (
            <button className="btn" onClick={stop}>Stop</button>
          ) : (
            <button className="btn primary" disabled={!src} onClick={() => src && (stage.current?.clear(), start(src))}>
              Start
            </button>
          )}
        </div>
        {state.error && <p className="error">{state.error}</p>}
        {state.recorded && <p className="notice small">Saved the feed as “{state.recorded}”. Open it in Videos to scrub.</p>}

        <Stage ref={stage} phase={state.phase} running={state.running}
          onPick={(x, y) => select(x, y)}
          hint={kind === "synthetic"
            ? "The demo skier needs no footage. Press Start to watch it hit the tricks listed above."
            : "Pick a source and press Start. Click a skier to follow only them."}
          overlay={
            <>
              {state.call && (
                <LowerThird visible={ltVisible} name={state.call.name} guess={state.call.guess}
                  certain={state.call.certain} confidence={state.call.confidence} />
              )}
              {state.locked != null && state.running && (
                <button className="follow-chip as-button" onClick={(e) => { e.stopPropagation(); unlock(); }}>
                  Following selected skier · Auto
                </button>
              )}
            </>
          } />

        <Timeline t={state.t} calls={state.calls} airborne={inFlight(state.phase)} />
        {kind === "synthetic" && (
          <p className="muted small note">
            Demo skier: a procedurally animated stick figure from the synthetic training generator.
            It skips pose estimation, so it shows how the call logic behaves, not how well the camera reads a real skier.
          </p>
        )}
      </div>

      <aside className="live-rail">
        <CallPanel partial={state.partial} call={state.call} inAir={inFlight(state.phase)} />
        <section className="panel">
          <header className="panel-head">
            <h2>This session</h2>
            <span className="muted small">
              {state.calls.length} {state.calls.length === 1 ? "jump" : "jumps"}
              {state.rejected > 0 && ` · ${state.rejected} not a jump`}
            </span>
          </header>
          {state.calls.length === 0 ? (
            <p className="muted small">Calls show up here as they land.</p>
          ) : (
            <ol className="session-calls">
              {state.calls.slice(0, 8).map((c) => (
                <li key={c.id}>
                  <span className="name">
                    {c.name}
                    {isUnsure(c) && <span className="muted small"> · trick unclear</span>}
                  </span>
                  <span className="num muted">{fmtTime(c.t_start)}</span>
                  <span className="num">{Math.round(c.confidence * 100)}%</span>
                </li>
              ))}
            </ol>
          )}
        </section>
      </aside>
    </div>
  );
}

function Timeline({ t, calls, airborne }: { t: number; calls: CallEvent[]; airborne: boolean }) {
  const track = useRef<HTMLDivElement>(null);
  const trackW = track.current?.clientWidth ?? 0;
  const span = Math.max(20, Math.ceil((t + 2) / 10) * 10);
  return (
    <div className="timeline" aria-label="Session timeline">
      <div className="track" ref={track}>
        {calls.map((c) => (
          <div key={c.id} className="air" title={isUnsure(c) ? `Jump, trick unclear (best guess: ${c.guess})` : c.name}
            style={{ left: `${(c.t_start / span) * 100}%`, width: `${Math.max(0.6, ((c.t_end - c.t_start) / span) * 100)}%` }}>
            <span>{c.name}</span>
          </div>
        ))}
        <div className={`playhead ${airborne ? "air-now" : ""}`} style={{ transform: `translateX(${(t / span) * trackW}px)` }} />
      </div>
      <div className="scale num muted">
        <span>0:00</span>
        <span>{fmtTime(t)}</span>
        <span>{fmtTime(span)}</span>
      </div>
    </div>
  );
}
