// REST client + shared types. Mirrors backend/trickfinder/api/main.py.

export type Components = {
  takeoff: string;
  axis: string;
  inversions: number;
  spin: number;
  direction: string;
  grab: string;
  landing: string | null;
  flags: string[];
};

export type Probs = Record<string, Record<string, number>>;

export type Prediction = {
  event_id?: string;
  jump_prob?: number;
  name: string;        // the call: a trick name, or "Jump" when the trick is unclear
  guess?: string;      // best-guess trick name, always present
  certain?: boolean;   // false = "Jump, trick unclear"
  components: Components;
  probs: Probs;
  confidence: number;
  spin_live: number;
  predictor: string;
};

export type CallEvent = Prediction & {
  type: "call";
  event_id: string;
  id: string;
  frame: number;
  air: [number, number];
  t_start: number;
  t_end: number;
  video_id: string | null;
  thumb: string | null;
};

export type StoredCall = {
  id: string;
  created_at: number;
  source: string;
  video_id: string | null;
  t_start: number;
  t_end: number;
  name: string;
  confidence: number;
  components: Components;
  probs: Probs;
  predictor: string;
  thumb: string | null;
  certain: number | boolean | null;
  guess: string | null;
};

export const isUnsure = (c: { certain?: number | boolean | null }) => c.certain === false || c.certain === 0;

export type Video = {
  id: string;
  path: string;
  title: string;
  source_url: string;
  author: string;
  license: string;
  attribution: string;
  fps: number;
  duration: number;
};

export type Clip = {
  id: string;
  video_id: string;
  start: number;
  end: number;
  transcript: string;
  components: Components | null;
  status: "proposed" | "confirmed" | "rejected";
  origin: string;
  name?: string;
  file?: string | null; // cut clip file, when `trickfinder cut-clips` has run
};

export type Taxonomy = {
  heads: Record<string, (string | number)[]>;
  grab_labels: Record<string, string>;
};

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text();
    let msg = body;
    try {
      msg = JSON.parse(body).detail ?? body;
    } catch {
      /* plain text */
    }
    throw new Error(msg || res.statusText);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((r) => json<{ predictor: string; commercial_use?: boolean; provenance?: unknown }>(r)),
  taxonomy: () => fetch("/api/taxonomy").then((r) => json<Taxonomy>(r)),
  compose: (components: Partial<Components>) =>
    fetch("/api/compose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ components }),
    }).then((r) => json<{ name: string; components: Components }>(r)),
  videos: () => fetch("/api/videos").then((r) => json<Video[]>(r)),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("title", file.name);
    return fetch("/api/videos", { method: "POST", body: fd }).then((r) => json<Video>(r));
  },
  calls: () => fetch("/api/calls").then((r) => json<StoredCall[]>(r)),
  deleteCall: (id: string) => fetch(`/api/calls/${id}`, { method: "DELETE" }).then((r) => json(r)),
  callToClip: (id: string) =>
    fetch(`/api/calls/${id}/to-clip`, { method: "POST" }).then((r) => json<{ id: string }>(r)),
  clips: (status?: string) =>
    fetch(`/api/clips${status ? `?status=${status}` : ""}`).then((r) => json<Clip[]>(r)),
  createClip: (body: { video_id: string; start: number; end: number; components: Partial<Components>; status?: "proposed" | "confirmed" }) =>
    fetch("/api/clips", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json<{ id: string; name: string; jumps: number | null; warning: string | null }>(r)),
  updateClip: (id: string, body: Partial<Pick<Clip, "status" | "start" | "end">> & { components?: Partial<Components> }) =>
    fetch(`/api/clips/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json(r)),
};

export const videoUrl = (id: string) => `/api/videos/${id}/file`;

// --- recorded-video analysis (backend/trickfinder/analysis/jobs.py) ---------
export type AnalysisState = {
  video_id: string;
  status: "none" | "queued" | "caching" | "analysing" | "done" | "error";
  progress: number;
  error: string | null;
};

export type AnalysisEvent = {
  id: string;
  track_id: number;
  t0: number;
  t1: number;
  lock_t: number;
  name: string;
  guess: string;
  certain: boolean;
  confidence: number;
  jump_prob: number;
  components: Components;
  probs: Probs;
  predictor: string;
  reads?: [number, string, number][];
};

export type AnalysisResult = {
  video_id: string;
  fps: number;
  width: number;
  height: number;
  predictor: string;
  athlete_lock: { t: number; x: number; y: number } | null;
  frames: {
    t: number[];
    athlete: (number | null)[];
    box: (number[] | null)[];
    pose: (number[][] | null)[];
    tracks: number[][][];   // per frame: [id, x1, y1, x2, y2][]
  };
  events: AnalysisEvent[];
  rejected: number;
};

export const analysisApi = {
  state: (id: string) => fetch(`/api/videos/${id}/analysis`).then((r) => json<AnalysisState>(r)),
  start: (id: string) => fetch(`/api/videos/${id}/analyze`, { method: "POST" }).then((r) => json<AnalysisState>(r)),
  result: (id: string) =>
    fetch(`/api/videos/${id}/analysis/result?ts=${Date.now()}`, { cache: "no-store" }).then((r) => json<AnalysisResult>(r)),
  split: (id: string) =>
    fetch(`/api/videos/${id}/split`, { method: "POST" }).then((r) =>
      json<{ kept: { clip: string; t0: number; t1: number; guess: string }[]; dropped: { t0: number; reason: string }[] }>(r)),
  athlete: (id: string, body: { t: number; x: number; y: number } | { clear: true }) =>
    fetch(`/api/videos/${id}/athlete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => json<AnalysisState>(r)),
};

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${m}:${r.toFixed(1).padStart(4, "0")}`;
}
