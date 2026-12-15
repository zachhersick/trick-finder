import { useEffect, useState } from "react";
import { api, fmtTime, isUnsure, type StoredCall } from "../api";
import { axisLabel, titleCase } from "../components/CallPanel";

export function RunSheet({ refreshKey, onSentToLabel }: { refreshKey: number; onSentToLabel: () => void }) {
  const [calls, setCalls] = useState<StoredCall[] | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    api.calls().then(setCalls);
  }, [refreshKey]);

  async function toLabel(c: StoredCall) {
    try {
      await api.callToClip(c.id);
      setMsg(`“${c.name}” added to the label queue.`);
      onSentToLabel();
    } catch (e) {
      setMsg((e as Error).message);
    }
  }
  async function remove(c: StoredCall) {
    await api.deleteCall(c.id);
    setCalls((cs) => cs?.filter((x) => x.id !== c.id) ?? null);
  }

  if (!calls) return <p className="muted pad">Loading…</p>;
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Run sheet</h1>
          <p className="muted">Every trick the system has called, newest first.</p>
        </div>
      </header>
      {msg && <p className="notice">{msg}</p>}
      {calls.length === 0 ? (
        <div className="empty">
          <p>No calls yet.</p>
          <p className="muted small">Start a session in Live. Each landed trick is logged here.</p>
        </div>
      ) : (
        <table className="sheet">
          <thead>
            <tr>
              <th aria-label="Frame" />
              <th>Trick</th>
              <th>Axis</th>
              <th>Grab</th>
              <th className="r">Spin</th>
              <th className="r">Confidence</th>
              <th>Clip</th>
              <th>Source</th>
              <th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {calls.map((c) => {
              const unsure = isUnsure(c);
              return (
              <tr key={c.id} className={unsure ? "is-unsure" : ""}>
                <td className="thumb">{c.thumb ? <img src={c.thumb} alt="" loading="lazy" /> : <span />}</td>
                <td className="name">
                  {c.name}
                  {unsure && <span className="guess">Trick unclear · guess {c.guess}</span>}
                </td>
                <td className="part">{axisLabel(c.components)}</td>
                <td className="part">{titleCase(c.components.grab)}</td>
                <td className="r num part">{c.components.spin}°</td>
                <td className="r num">{Math.round(c.confidence * 100)}%</td>
                <td className="num muted">{fmtTime(c.t_start)}–{fmtTime(c.t_end)}</td>
                <td className="muted">{c.source === "synthetic" ? "Demo" : titleCase(c.source)}</td>
                <td className="actions">
                  {c.video_id && <button className="btn small ghost" onClick={() => toLabel(c)}>Label</button>}
                  <button className="btn small ghost" onClick={() => remove(c)} aria-label={`Delete ${c.name}`}>Delete</button>
                </td>
              </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
