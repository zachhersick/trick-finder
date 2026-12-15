import { useCallback, useEffect, useState } from "react";
import { api, fmtTime, type Video } from "../api";
import { PlayerView } from "./PlayerView";

/** Recorded videos: pick one, analyse it once, then scrub freely. */
export function VideosView({ onAnalysed }: { onAnalysed: () => void }) {
  const [videos, setVideos] = useState<Video[]>([]);
  const [sel, setSel] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(() => {
    api.videos().then((vs) => {
      setVideos(vs);
      setSel((s) => s ?? vs[0]?.id ?? null);
    });
  }, []);
  useEffect(load, [load]);

  async function upload(file: File) {
    setUploading(true); setErr(null);
    try {
      const v = await api.upload(file);
      setVideos((vs) => [v, ...vs]);
      setSel(v.id);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  const video = videos.find((v) => v.id === sel) ?? null;
  return (
    <div className="videos-layout">
      <aside className="video-list">
        <label className="btn small upload">
          {uploading ? "Uploading…" : "Upload video"}
          <input type="file" accept="video/*" hidden disabled={uploading}
            onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
        </label>
        {err && <p className="error small">{err}</p>}
        <ul>
          {videos.map((v) => (
            <li key={v.id}>
              <button className={v.id === sel ? "on" : ""} onClick={() => setSel(v.id)}>
                <span className="name">{v.title}</span>
                <span className="muted small num">{fmtTime(v.duration || 0)}</span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      {video ? <PlayerView key={video.id} video={video} onAnalysed={onAnalysed} /> : <div className="empty">Upload a video to start.</div>}
    </div>
  );
}
