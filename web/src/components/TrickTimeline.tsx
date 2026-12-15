import { useRef } from "react";
import { fmtTime } from "../api";

export type Marker = { id: string; t0: number; t1: number; label: string; unsure?: boolean };

type Props = {
  duration: number;
  time: number;
  analysedTo: number;          // seconds of the video already analysed
  markers: Marker[];
  activeId?: string | null;
  onSeek: (t: number) => void;
};

/** Scrub bar: drag or click anywhere to seek; trick markers jump to that trick. */
export function TrickTimeline({ duration, time, analysedTo, markers, activeId, onSeek }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const pct = (t: number) => `${(Math.min(Math.max(t, 0), duration || 1) / (duration || 1)) * 100}%`;

  const seekFromEvent = (clientX: number) => {
    const r = ref.current?.getBoundingClientRect();
    if (!r || !duration) return;
    onSeek(Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * duration);
  };

  return (
    <div className="scrubber">
      <div
        ref={ref}
        className="scrub-track"
        role="slider"
        aria-label="Seek"
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(time)}
        tabIndex={0}
        onPointerDown={(e) => {
          dragging.current = true;
          (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
          seekFromEvent(e.clientX);
        }}
        onPointerMove={(e) => dragging.current && seekFromEvent(e.clientX)}
        onPointerUp={() => (dragging.current = false)}
      >
        <span className="scrub-analysed" style={{ width: pct(analysedTo) }} />
        <span className="scrub-played" style={{ width: pct(time) }} />
        {markers.map((m) => (
          <button
            key={m.id}
            className={`scrub-marker ${m.unsure ? "unsure" : ""} ${activeId === m.id ? "on" : ""}`}
            style={{ left: pct(m.t0), width: `max(6px, ${pct(m.t1 - m.t0)})` }}
            title={`${fmtTime(m.t0)} · ${m.label}`}
            aria-label={`Jump to ${m.label} at ${fmtTime(m.t0)}`}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              onSeek(Math.max(0, m.t0 - 1.0));
            }}
          />
        ))}
        <span className="scrub-head" style={{ left: pct(time) }} />
      </div>
      <div className="scrub-times num muted small">
        <span>{fmtTime(time)}</span>
        <span>{fmtTime(duration)}</span>
      </div>
    </div>
  );
}
