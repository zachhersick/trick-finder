// Broadcast lower-third: the trick name, bottom-left over the video.
// Appears when a jump's call locks (just after landing) and stays a few
// seconds. Unsure calls read "Jump" with the best guess underneath.

type Props = {
  visible: boolean;
  name: string;
  guess?: string | null;
  certain?: boolean | null;
  confidence?: number;
};

export function LowerThird({ visible, name, guess, certain, confidence }: Props) {
  const unsure = certain === false;
  return (
    <div className={`lower-third ${visible ? "show" : ""}`} aria-live="polite" aria-hidden={!visible}>
      <span className="lt-bar" />
      <div className="lt-body">
        <div className="lt-name">{name}</div>
        <div className="lt-sub">
          {unsure ? <>Trick unclear · best guess {guess}</> : confidence != null ? <>{Math.round(confidence * 100)}% confidence</> : null}
        </div>
      </div>
    </div>
  );
}
