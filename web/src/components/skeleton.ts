// Draws a Halpe-26 pose on a canvas (the video player overlay).

// Halpe-26 bones (see backend/trickfinder/pose/keypoints.py)
export const EDGES: [number, number][] = [
  [17, 18], [18, 5], [18, 6], [5, 7], [7, 9], [6, 8], [8, 10], [18, 19], [19, 11], [19, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [15, 20], [15, 24], [16, 21], [16, 25], [0, 1], [0, 2],
];
const CONF = 0.3;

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
