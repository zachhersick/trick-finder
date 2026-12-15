import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { LabelView } from "./views/LabelView";
import { LiveView } from "./views/LiveView";
import { RunSheet } from "./views/RunSheet";
import { VideosView } from "./views/VideosView";

type Tab = "videos" | "live" | "sheet" | "label";
const TABS: { key: Tab; label: string }[] = [
  { key: "videos", label: "Videos" },
  { key: "live", label: "Live" },
  { key: "sheet", label: "Run sheet" },
  { key: "label", label: "Label" },
];

export function App() {
  const [tab, setTab] = useState<Tab>("videos");
  const [predictor, setPredictor] = useState<string | null>(null);
  const [nonCommercial, setNonCommercial] = useState(false);
  const [offline, setOffline] = useState(false);
  const [sheetKey, setSheetKey] = useState(0);
  const [labelKey, setLabelKey] = useState(0);

  useEffect(() => {
    api.health().then((h) => { setPredictor(h.predictor); setNonCommercial(h.commercial_use === false); })
      .catch(() => setOffline(true));
  }, []);
  const bumpSheet = useCallback(() => setSheetKey((k) => k + 1), []);
  const bumpLabel = useCallback(() => setLabelKey((k) => k + 1), []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 20" width="30" height="19" aria-hidden="true">
            <path d="M1 19 L10 5 L15 11 L20 2 L31 19" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
          </svg>
          <span>Trick Finder</span>
        </div>
        <nav>
          {TABS.map((t) => (
            <button key={t.key} className={tab === t.key ? "on" : ""} onClick={() => setTab(t.key)}>{t.label}</button>
          ))}
        </nav>
        <div className="status small">
          {offline ? (
            <span className="error-text">API offline. Start it with <code>uvicorn trickfinder.api.main:app</code></span>
          ) : predictor ? (
            <span className="muted">
              Predictor: {predictor === "model" ? "trained model" : "heuristic (no model trained yet)"}
              {nonCommercial && <span className="error-text"> · licensed for non-commercial use only</span>}
            </span>
          ) : null}
        </div>
      </header>
      <main>
        {tab === "videos" && <VideosView onAnalysed={bumpSheet} />}
        {/* Live stays mounted so a session keeps running while you check other tabs. */}
        <div hidden={tab !== "live"}><LiveView onCall={bumpSheet} /></div>
        {tab === "sheet" && <RunSheet refreshKey={sheetKey} onSentToLabel={bumpLabel} />}
        {tab === "label" && <LabelView refreshKey={labelKey} />}
      </main>
    </div>
  );
}
