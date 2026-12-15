import { useCallback, useEffect, useRef, useState } from "react";
import type { CallEvent, Prediction } from "./api";

export type Source =
  | { kind: "synthetic"; calls?: string[] }
  | { kind: "webcam"; index: number; record?: boolean }
  | { kind: "url"; url: string; record?: boolean };

// idle: no skier · riding: on the snow · airborne: in flight · landing: just touched down,
// the one call for this jump is about to lock in.
export type Phase = "idle" | "riding" | "airborne" | "landing";
export const inFlight = (p: Phase) => p === "airborne" || p === "landing";

export type FrameEvent = {
  type: "frame";
  frame: number;
  t: number;
  image: string;
  pose: number[][] | null;
  phase: Phase;
  athlete?: number | null;
  locked?: number | null;
  tracks?: { id: number; box: number[] }[];
};

type Meta = { fps: number; width: number; height: number; predictor: string; source: string };

export type SessionState = {
  running: boolean;
  meta: Meta | null;
  phase: Phase;
  t: number;
  partial: Prediction | null;
  call: CallEvent | null;      // most recent final call
  calls: CallEvent[];          // this session
  rejected: number;            // events the system decided were not jumps
  callAt: number | null;       // Date.now() when the last call arrived (lower third timing)
  locked: number | null;       // operator-selected skier, if any
  recorded: string | null;     // title of the saved recording, once the session ends
  error: string | null;
};

const initial: SessionState = {
  running: false, meta: null, phase: "idle", t: 0, partial: null, call: null, calls: [], rejected: 0, callAt: null, locked: null, recorded: null, error: null,
};

/** WebSocket session. Frames go to `onFrame` (drawn imperatively), not state. */
export function useSession(onFrame: (f: FrameEvent) => void) {
  const [state, setState] = useState<SessionState>(initial);
  const ws = useRef<WebSocket | null>(null);
  const frameCb = useRef(onFrame);
  frameCb.current = onFrame;

  const stop = useCallback(() => {
    ws.current?.send(JSON.stringify({ action: "stop" }));
  }, []);

  const start = useCallback((source: Source) => {
    ws.current?.close();
    setState({ ...initial, running: true });
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const sock = new WebSocket(`${proto}://${location.host}/ws/session`);
    ws.current = sock;
    sock.onopen = () => sock.send(JSON.stringify({ action: "start", source }));
    sock.onerror = () => setState((s) => ({ ...s, error: "Lost connection to the analysis server.", running: false }));
    sock.onmessage = (msg) => {
      const e = JSON.parse(msg.data);
      switch (e.type) {
        case "frame":
          frameCb.current(e);
          // Throttle React updates: time + phase only.
          if (e.frame % 3 === 0) setState((s) => (s.phase === e.phase && Math.abs(s.t - e.t) < 0.09 ? s : { ...s, t: e.t, phase: e.phase }));
          break;
        case "meta":
          setState((s) => ({ ...s, meta: e }));
          break;
        case "phase":
          // A new jump starts: clear the previous live read.
          setState((s) => ({ ...s, phase: e.phase, partial: e.phase === "airborne" ? null : s.partial }));
          break;
        case "partial":
          setState((s) => ({ ...s, partial: e }));
          break;
        case "call":
          // Exactly one call per jump (event_id); replace rather than duplicate if ever re-sent.
          setState((s) => ({ ...s, call: e, partial: null, callAt: Date.now(),
            calls: [e, ...s.calls.filter((c) => c.event_id !== e.event_id)] }));
          break;
        case "no_trick":
          setState((s) => ({ ...s, partial: null, rejected: s.rejected + 1 }));
          break;
        case "selected":
          setState((s) => ({ ...s, locked: e.track_id ?? null }));
          break;
        case "recorded":
          setState((s) => ({ ...s, recorded: e.video?.title ?? "recording" }));
          break;
        case "error":
          setState((s) => ({ ...s, error: e.message }));
          break;
        case "end":
          setState((s) => ({ ...s, running: false, phase: "idle" }));
          sock.close();
          break;
      }
    };
  }, []);

  useEffect(() => () => ws.current?.close(), []);
  /** Click on the stage, in displayed-image pixels: follow that skier. */
  const select = useCallback((x: number, y: number) => {
    ws.current?.send(JSON.stringify({ action: "select", x, y }));
  }, []);
  const unlock = useCallback(() => {
    ws.current?.send(JSON.stringify({ action: "unlock" }));
  }, []);

  return { state, start, stop, select, unlock };
}
