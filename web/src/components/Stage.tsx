import { forwardRef, useImperativeHandle, useRef } from "react";
import { inFlight, type FrameEvent, type Phase } from "../useSession";

// Halpe-26 bones (see backend/trickfinder/pose/keypoints.py)
export const EDGES: [number, number][] = [
  [17, 18], [18, 5], [18, 6], [5, 7], [7, 9], [6, 8], [8, 10], [18, 19], [19, 11], [19, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [15, 20], [15, 24], [16, 21], [16, 25], [0, 1], [0, 2],
];
const CONF = 0.3;

export type StageHandle = { draw: (f: FrameEvent) => void; clear: () => void };

type Props = {
  phase: Phase;
  running: boolean;
  hint: string;
  onPick?: (x: number, y: number) => void;   // click, in displayed-image pixels
  overlay?: React.ReactNode;                 // e.g. the lower third
};

export const Stage = forwardRef<StageHandle, Props>(function Stage({ phase, running, hint, onPick, overlay }, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const img = useRef<HTMLImageElement>(new Image());
  const latest = useRef<FrameEvent | null>(null);

  useImperativeHandle(ref, () => ({
    draw(f) {
      latest.current = f;
      const im = img.current;
      im.onload = () => {
        const c = canvas.current;
        const fr = latest.current;
        if (!c || !fr) return;
        if (c.width !== im.naturalWidth) c.width = im.naturalWidth;
        if (c.height !== im.naturalHeight) c.height = im.naturalHeight;
        const g = c.getContext("2d")!;
        g.drawImage(im, 0, 0);
        g.lineWidth = Math.max(1, c.width / 640);
        g.strokeStyle = "rgba(255,255,255,0.35)";
        for (const t of fr.tracks ?? []) {
          if (t.id === fr.athlete) continue;
          g.strokeRect(t.box[0], t.box[1], t.box[2] - t.box[0], t.box[3] - t.box[1]);
        }
        if (fr.pose) drawSkeleton(g, fr.pose, inFlight(fr.phase), c.width);
      };
      im.src = f.image;
    },
    clear() {
      const c = canvas.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    },
  }));

  const label = !running ? "Stopped"
    : phase === "airborne" ? "In the air"
    : phase === "landing" ? "Landed, making the call"
    : phase === "riding" ? "Riding"
    : "Looking for a skier";
  return (
    <div className="stage">
      <canvas ref={canvas} width={960} height={540} onClick={(e) => {
        const c = canvas.current;
        if (!c || !onPick) return;
        const r = c.getBoundingClientRect();
        // canvas is object-fit: contain; map the click into image pixels
        const s = Math.min(r.width / c.width, r.height / c.height);
        const ox = (r.width - c.width * s) / 2, oy = (r.height - c.height * s) / 2;
        onPick((e.clientX - r.left - ox) / s, (e.clientY - r.top - oy) / s);
      }} />
      {overlay}
      {!running && !latest.current && <div className="stage-empty">{hint}</div>}
      <div className={`phase-chip phase-${inFlight(phase) ? "air" : phase}`}>
        <span className="dot" />
        {label}
      </div>
    </div>
  );
});

export function drawSkeleton(g: CanvasRenderingContext2D, pose: number[][], air: boolean, width: number) {
  const w = Math.max(2, width / 320);
  g.lineCap = "round";
  for (const pass of [0, 1]) {
    g.lineWidth = pass === 0 ? w + 2.5 : w;
    g.strokeStyle = pass === 0 ? "rgba(15,23,32,0.55)" : air ? "#8CC4EC" : "rgba(255,255,255,0.92)";
    g.beginPath();
    for (const [a, b] of EDGES) {
      const p = pose[a], q = pose[b];
      if (p[2] < CONF || q[2] < CONF) continue;
      g.moveTo(p[0], p[1]);
      g.lineTo(q[0], q[1]);
    }
    g.stroke();
  }
  // Hands: the part that matters for grabs.
  g.fillStyle = air ? "#8CC4EC" : "#ffffff";
  for (const i of [9, 10]) {
    const p = pose[i];
    if (p[2] < CONF) continue;
    g.beginPath();
    g.arc(p[0], p[1], w * 1.8, 0, Math.PI * 2);
    g.fill();
  }
}
