from __future__ import annotations

from dataclasses import dataclass, field

from ..taxonomy import TrickComponents, compose_name

# Shown instead of a trick name when the predictor isn't sure what the trick
# was. The best guess still travels along as `guess`.
UNSURE_NAME = "Jump"


@dataclass
class Prediction:
    components: TrickComponents
    probs: dict[str, dict[str, float]]   # head -> value -> probability
    confidence: float
    spin_live: float = 0.0               # continuous degrees measured so far
    grab_span: tuple[int, int] | None = None
    predictor: str = "heuristic"
    jump_prob: float = 1.0               # P(this was really a jump), gates the call
    unsure_below: float = 0.0            # confidence under this = "trick unclear" (set per predictor)
    extra: dict = field(default_factory=dict)

    @property
    def guess(self) -> str:
        """Best-guess trick name, always available."""
        return compose_name(self.components)

    @property
    def certain(self) -> bool:
        return self.confidence >= self.unsure_below

    @property
    def name(self) -> str:
        """What to call it: the trick when confident, otherwise just "Jump"."""
        return self.guess if self.certain else UNSURE_NAME

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "guess": self.guess,
            "certain": self.certain,
            "components": self.components.to_dict(),
            "probs": self.probs,
            "confidence": round(self.confidence, 3),
            "spin_live": round(self.spin_live, 1),
            "predictor": self.predictor,
            "jump_prob": round(float(self.jump_prob), 3),
        }
