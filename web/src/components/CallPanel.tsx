import { isUnsure, type Components, type Prediction } from "../api";

const AXIS: Record<string, string> = {
  flat: "Flat", cork: "Cork", bio: "Bio", rodeo: "Rodeo", misty: "Misty",
  backflip: "Backflip", frontflip: "Frontflip",
};
const MULT: Record<number, string> = { 2: "Double ", 3: "Triple " };

export const titleCase = (s: string) => s.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());

export function axisLabel(c: Components) {
  return c.axis === "flat" ? "Flat" : `${MULT[c.inversions] ?? ""}${AXIS[c.axis] ?? c.axis}`;
}

type Props = { partial: Prediction | null; call: Prediction | null; inAir: boolean };

export function CallPanel({ partial, call, inAir }: Props) {
  const live = inAir && partial;
  const p = live ? partial : call;
  return (
    <section className="panel call-panel" aria-live="polite">
      <header className="panel-head">
        <h2>{live ? "Reading the trick" : "Last call"}</h2>
        {p && <span className="muted small">{p.predictor === "model" ? "Trained model" : "Heuristic"}</span>}
      </header>

      {!p ? (
        <p className="call-empty">{inAir ? "Skier is airborne…" : "Waiting for a hit."}</p>
      ) : (
        <>
          {(() => {
            const unsure = !live && isUnsure(p);
            return (
              <>
                {/* In flight the live read always shows its running guess. */}
                <div className={`call-name ${live ? "is-live" : ""}`}>{live ? p.guess ?? p.name : p.name}</div>
                {unsure && (
                  <p className="unsure-note">
                    Trick unclear. Best guess: <strong>{p.guess}</strong>
                  </p>
                )}
                {!live && <Confidence value={p.confidence} unsure={unsure} />}
              </>
            );
          })()}
          {live && (
            <div className="live-spin">
              <span className="num">{Math.round(p.spin_live)}°</span>
              <span className="muted"> of rotation so far</span>
            </div>
          )}
          {p.components.flags?.includes("landing_mismatch") && (
            <p className="flag">Landing stance doesn't match the spin count. Worth a second look.</p>
          )}
          <div className={!live && isUnsure(p) ? "is-guess" : ""}>
          {!live && isUnsure(p) && <p className="guess-label">Best guess, by part</p>}
          <SpinStrip probs={p.probs.spin} value={p.components.spin} />
          <dl className="components">
            <Row label="Axis" value={axisLabel(p.components)} p={p.probs.axis?.[p.components.axis]} />
            <Row label="Grab" value={titleCase(p.components.grab)} p={p.probs.grab?.[p.components.grab]} />
            <Row label="Takeoff" value={titleCase(p.components.takeoff)} p={p.probs.takeoff?.[p.components.takeoff]} />
            <Row label="Landing" value={titleCase(p.components.landing ?? "")} p={p.probs.landing?.[p.components.landing ?? ""]} />
          </dl>
          </div>
        </>
      )}
    </section>
  );
}

function Confidence({ value, unsure }: { value: number; unsure: boolean }) {
  const pct = Math.round(value * 100);
  const word = unsure ? "Not sure which trick" : value >= 0.85 ? "Confident" : "Likely";
  return (
    <div className="confidence">
      <span className="num">{pct}%</span>
      <span className="muted">{word}</span>
    </div>
  );
}

function Row({ label, value, p }: { label: string; value: string; p?: number }) {
  return (
    <div className="comp-row">
      <dt>{label}</dt>
      <dd>
        <span>{value}</span>
        <span className="meter" aria-label={`${Math.round((p ?? 0) * 100)} percent`}>
          <span style={{ width: `${Math.round((p ?? 0) * 100)}%` }} />
        </span>
      </dd>
    </div>
  );
}

// How skiers say spins: a 720 is a "7".
const SHORT: Record<number, string> = {
  0: "0", 180: "180", 360: "3", 540: "5", 720: "7", 900: "9", 1080: "10", 1260: "12", 1440: "14",
};

/** Spin as a distribution over 180° steps, like a coverage-probability strip. */
function SpinStrip({ probs, value }: { probs?: Record<string, number>; value: number }) {
  if (!probs) return null;
  const steps = Object.keys(probs).map(Number).filter((s) => s <= 1440);
  const max = Math.max(...steps.map((s) => probs[String(s)]));
  return (
    <div className="spin-strip">
      <div className="spin-head">
        <span className="label">Spin</span>
        <span className="num">{value}°</span>
      </div>
      <div className="spin-cells">
        {steps.map((s) => {
          const v = probs[String(s)] / (max || 1);
          return (
            <div key={s} className={`spin-cell ${s === value ? "on" : ""}`} title={`${s}°: ${Math.round(probs[String(s)] * 100)}%`}>
              <span className="bar" style={{ transform: `scaleY(${Math.max(0.06, v)})` }} />
              <span className="tick">{SHORT[s] ?? s}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
