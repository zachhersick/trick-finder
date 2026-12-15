"""Trick taxonomy: the contract between every part of the system.

A trick is never predicted as one opaque class. Models predict *components*
(takeoff stance, axis, inversions, spin, direction, grab, landing stance) and
`compose_name` turns them into the call a skier would say. `parse_call` goes
the other way, turning a spoken call ("switch dub ten japan") into components,
which is how transcripts become training labels.

Changing a value list below changes model output shapes: retrain after edits.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------------------
# Naming convention. All naming choices live here.
# ---------------------------------------------------------------------------
NAMING = {
    # Append "Switch" when a forward takeoff lands backwards, e.g. "Japan 5 Switch".
    "landing_suffix": True,
    # Prefix the spin direction, e.g. "Left Japan 3".
    "include_direction": False,
}

# ---------------------------------------------------------------------------
# Component vocabularies (order = model class index).
# ---------------------------------------------------------------------------
TAKEOFFS = ("forward", "switch")
AXES = ("flat", "cork", "bio", "rodeo", "misty", "backflip", "frontflip")
INVERSIONS = (0, 1, 2, 3)
SPINS = tuple(range(0, 1981, 180))  # 0, 180, 360 ... 1980
DIRECTIONS = ("unknown", "left", "right")
GRABS = (
    "none", "japan", "mute", "safety", "tail", "critical",
    "blunt", "octo", "nose", "truck_driver",
)
LANDINGS = ("forward", "switch")

HEADS: dict[str, tuple] = {
    "takeoff": TAKEOFFS,
    "axis": AXES,
    "inversions": INVERSIONS,
    "spin": SPINS,
    "direction": DIRECTIONS,
    "grab": GRABS,
    "landing": LANDINGS,
}

OFF_AXIS = {"cork", "bio", "rodeo", "misty"}
FLIPS = {"backflip", "frontflip"}

SPIN_SHORT = {
    180: "180", 360: "3", 540: "5", 720: "7", 900: "9", 1080: "10",
    1260: "12", 1440: "14", 1620: "16", 1800: "18", 1980: "19",
}
MULTIPLIER = {2: "Double", 3: "Triple"}
GRAB_LABEL = {g: g.replace("_", " ").title() for g in GRABS}
AXIS_LABEL = {
    "cork": "Cork", "bio": "Bio", "rodeo": "Rodeo", "misty": "Misty",
    "backflip": "Backflip", "frontflip": "Frontflip",
}


@dataclass
class TrickComponents:
    takeoff: str = "forward"
    axis: str = "flat"
    inversions: int = 0
    spin: int = 0
    direction: str = "unknown"
    grab: str = "none"
    landing: str | None = None  # None = infer from takeoff + spin
    flags: list[str] = field(default_factory=list)

    def expected_landing(self) -> str:
        half_turns_odd = (self.spin // 180) % 2 == 1
        switch = (self.takeoff == "switch") != half_turns_odd
        return "switch" if switch else "forward"

    def normalized(self) -> "TrickComponents":
        """Fill defaults, enforce consistency, and flag contradictions."""
        c = TrickComponents(**{**asdict(self), "flags": list(self.flags)})
        if c.axis in OFF_AXIS | FLIPS and c.inversions == 0:
            c.inversions = 1
        if c.axis == "flat" and c.inversions > 0:
            c.axis = "cork" if c.spin >= 360 else "backflip"
        expected = c.expected_landing()
        if c.landing is None:
            c.landing = expected
        elif c.landing != expected and "landing_mismatch" not in c.flags:
            c.flags.append("landing_mismatch")
        return c

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrickComponents":
        keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in keys})


def compose_name(c: TrickComponents, naming: dict | None = None) -> str:
    """Components -> human call.

    Grabbed tricks use short spin numbers ("Japan 3", "Double Cork 10 Mute");
    ungrabbed tricks use full degrees ("360", "Double Cork 1080").
    """
    naming = {**NAMING, **(naming or {})}
    c = c.normalized()
    grabbed = c.grab != "none"
    grab = GRAB_LABEL[c.grab] if grabbed else ""
    num = (SPIN_SHORT[c.spin] if grabbed else str(c.spin)) if c.spin else ""

    if c.axis in FLIPS:
        mult = MULTIPLIER.get(c.inversions, "")
        core = " ".join(p for p in (grab, mult, AXIS_LABEL[c.axis], num) if p)
    elif c.axis in OFF_AXIS:
        mult = MULTIPLIER.get(c.inversions, "")
        core = " ".join(p for p in (mult, AXIS_LABEL[c.axis], num or "0", grab) if p)
    else:  # flat
        if c.spin == 0:
            core = grab or "Straight Air"
        else:
            core = " ".join(p for p in (grab, num) if p)

    parts = []
    if naming["include_direction"] and c.direction != "unknown" and c.spin:
        parts.append(c.direction.title())
    if c.takeoff == "switch":
        parts.append("Switch")
    parts.append(core)
    # A switch takeoff already says "Switch" up front; the suffix only marks a
    # forward takeoff that ends backwards.
    if naming["landing_suffix"] and c.takeoff == "forward" and c.landing == "switch":
        parts.append("Switch")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Spoken-call parser
# ---------------------------------------------------------------------------
_PHRASES = [
    (r"\bone[\s-]?eighty\b", "180"),
    (r"\bthree[\s-]?sixty\b", "360"),
    (r"\bfive[\s-]?forty\b", "540"),
    (r"\bseven[\s-]?twenty\b", "720"),
    (r"\bten[\s-]?eighty\b", "1080"),
    (r"\btwelve[\s-]?sixty\b", "1260"),
    (r"\bfourteen[\s-]?forty\b", "1440"),
    (r"\bflat[\s-]?spin\b", "flat"),
    (r"\bback[\s-]?flip\b", "backflip"),
    (r"\bfront[\s-]?flip\b", "frontflip"),
    (r"\btruck[\s-]?driver\b", "truckdriver"),
    (r"\bto switch\b", "switchland"),
]
_SPIN_WORDS = {
    "180": 180,
    "3": 360, "three": 360, "360": 360,
    "5": 540, "five": 540, "540": 540,
    "7": 720, "seven": 720, "720": 720,
    "9": 900, "nine": 900, "900": 900,
    "10": 1080, "ten": 1080, "1080": 1080,
    "12": 1260, "twelve": 1260, "1260": 1260,
    "14": 1440, "fourteen": 1440, "1440": 1440,
    "16": 1620, "sixteen": 1620, "1620": 1620,
    "18": 1800, "eighteen": 1800, "1800": 1800,
    "19": 1980, "nineteen": 1980, "1980": 1980,
}
_MULT_WORDS = {"dub": 2, "double": 2, "triple": 3, "trip": 3}
_AXIS_WORDS = {
    "cork": "cork", "corked": "cork", "bio": "bio", "rodeo": "rodeo",
    "misty": "misty", "flat": "flat", "backflip": "backflip", "flip": "backflip",
    "frontflip": "frontflip",
}
_GRAB_WORDS = {
    "japan": "japan", "mute": "mute", "safety": "safety", "tail": "tail",
    "critical": "critical", "blunt": "blunt", "octo": "octo", "octograb": "octo",
    "nose": "nose", "tip": "nose", "truckdriver": "truck_driver",
}


def parse_call(text: str) -> TrickComponents | None:
    """Spoken call -> components. Returns None if the text names no trick."""
    s = text.lower()
    for pat, rep in _PHRASES:
        s = re.sub(pat, rep, s)
    tokens = re.findall(r"[a-z]+|\d+", s)

    takeoff, landing = "forward", None
    axis, mult, spin, grab, direction = None, None, None, "none", "unknown"
    seen_trick = False
    for tok in tokens:
        if tok == "switch":
            if seen_trick:
                landing = "switch"
            else:
                takeoff = "switch"
        elif tok == "switchland":
            landing = "switch"
        elif tok in ("left", "right"):
            direction = tok
        elif tok in _MULT_WORDS:
            mult, seen_trick = _MULT_WORDS[tok], True
        elif tok in _AXIS_WORDS:
            axis, seen_trick = _AXIS_WORDS[tok], True
        elif tok in _GRAB_WORDS:
            grab, seen_trick = _GRAB_WORDS[tok], True
        elif tok in _SPIN_WORDS and spin is None:
            spin, seen_trick = _SPIN_WORDS[tok], True

    if not seen_trick:
        return None
    # A lone number inside a longer sentence ("the top 12 men") is not a call.
    only_number = axis is None and mult is None and grab == "none" and takeoff == "forward" and landing is None
    if only_number and len(tokens) > 3:
        return None
    spin = spin or 0
    if axis is None:
        axis = ("cork" if spin else "backflip") if mult else "flat"
    inversions = mult or (1 if axis in OFF_AXIS | FLIPS else 0)
    return TrickComponents(
        takeoff=takeoff, axis=axis, inversions=inversions, spin=spin,
        direction=direction, grab=grab, landing=landing,
    ).normalized()


_LABEL_FILLER = {"a", "an", "with", "and", "the", "grab", "spin", "to", "of"}


def check_label(text: str, given: set[str] | frozenset = frozenset()) -> list[str]:
    """What `parse_call` would silently get wrong about a written label.

    `parse_call` is lenient on purpose (it reads speech), so it drops words it
    doesn't know and fills gaps with defaults: "nosebutter 540" comes back as a
    540 air, "double 1080" as a cork, "cork 450" as spin 0, "crotch grab" loses
    the grab. For training labels that is wrong, so this lists every such case.
    An empty list means the label maps cleanly onto the taxonomy.

    `given`: component columns set explicitly elsewhere (e.g. a manifest's
    `axis` column), so assumptions about them aren't reported.
    """
    s = text.lower()
    for pat, rep in _PHRASES:
        s = re.sub(pat, rep, s)
    tokens = re.findall(r"[a-z]+|\d+", s)
    problems: list[str] = []
    unknown = [t for t in tokens if not t.isdigit() and t not in _LABEL_FILLER
               and t not in ("switch", "switchland", "left", "right")
               and t not in _MULT_WORDS and t not in _AXIS_WORDS and t not in _GRAB_WORDS
               and t not in _SPIN_WORDS]
    if unknown:
        problems.append(f"words the taxonomy can't represent: {' '.join(dict.fromkeys(unknown))}")
    bad_nums = [t for t in tokens if t.isdigit() and t not in _SPIN_WORDS]
    if bad_nums:
        problems.append(f"not a spin the taxonomy knows (multiples of 180 up to 1980): {', '.join(bad_nums)}")
    spins = {_SPIN_WORDS[t] for t in tokens if t in _SPIN_WORDS}
    if len(spins) > 1:
        problems.append(f"more than one spin: {sorted(spins)}")
    grabs = list(dict.fromkeys(_GRAB_WORDS[t] for t in tokens if t in _GRAB_WORDS))
    if len(grabs) > 1:
        problems.append(f"more than one grab ({', '.join(grabs)}); only one can be stored")
    has_axis = any(t in _AXIS_WORDS for t in tokens)
    if any(t in _MULT_WORDS for t in tokens) and not has_axis and "axis" not in given:
        problems.append("axis not stated; it would be assumed " + ("cork" if spins else "backflip"))
    if "flip" in tokens and "axis" not in given:
        problems.append("'flip' would be read as a backflip")
    if not problems and parse_call(text) is None:
        problems.append("names no trick")
    return problems


# Words that may sit inside a spoken call without ending it ("cork seven with a
# mute grab"), and words that introduce one ("I'm gonna do a nine").
_PAIRS = {
    ("one", "eighty"): "180", ("three", "sixty"): "360", ("five", "forty"): "540",
    ("seven", "twenty"): "720", ("ten", "eighty"): "1080", ("twelve", "sixty"): "1260",
    ("fourteen", "forty"): "1440", ("sixteen", "twenty"): "1620",
    ("back", "flip"): "backflip", ("front", "flip"): "frontflip", ("truck", "driver"): "truckdriver",
    ("flat", "spin"): "flat", ("to", "switch"): "switchland",
}
_FILLER = {"a", "an", "with", "and", "the", "grab", "grabbing", "into", "uh", "um", "to", "of", "spin"}
_TRIGGER = {"do", "doing", "try", "trying", "throw", "throwing", "hit", "hitting", "gonna", "going",
            "huck", "send", "a", "an", "it's", "its", "that's", "thats"}


def _word_kind(w: str) -> str | None:
    """'core' (spin/axis/grab/multiplier), 'mod' (switch/left/right), or None."""
    if w in _SPIN_WORDS or w in _MULT_WORDS or w in _AXIS_WORDS or w in _GRAB_WORDS or w in (
            "backflip", "frontflip", "truckdriver", "flat"):
        return "core"
    if w in ("switch", "left", "right", "switchland"):
        return "mod"
    return None


def find_calls(words: list[dict], max_filler: int = 2, max_pause_s: float = 1.0) -> list[dict]:
    """Trick calls spoken inside ordinary speech.

    `words`: [{"w": str, "start": s, "end": s}, ...] (e.g. faster-whisper word
    timestamps). Returns [{"text", "start", "end", "components"}], one per
    call: maximal runs of trick vocabulary, allowing a couple of filler words
    in between. A call made of a bare number ("nine") only counts right after
    a trigger word ("gonna do a nine"), so "the top 12 men" is not a call.
    """
    raw = []
    for w in words:
        for piece in re.findall(r"[a-z']+|\d+", w["w"].lower()):
            raw.append({"w": piece, "start": w["start"], "end": w["end"]})
    # Two-word phrases arrive as separate words ("three" "sixty"): merge them.
    toks, i = [], 0
    while i < len(raw):
        if i + 1 < len(raw) and (raw[i]["w"], raw[i + 1]["w"]) in _PAIRS:
            toks.append({"w": _PAIRS[(raw[i]["w"], raw[i + 1]["w"])], "start": raw[i]["start"],
                         "end": raw[i + 1]["end"]})
            i += 2
        else:
            toks.append(raw[i]); i += 1
    calls, i, n = [], 0, len(toks)
    while i < n:
        if _word_kind(toks[i]["w"]) is None:
            i += 1
            continue
        j, last, gap = i, i, 0
        while j + 1 < n:
            if toks[j + 1]["start"] - toks[j]["end"] > max_pause_s:
                break              # a pause ends the call
            k = _word_kind(toks[j + 1]["w"])
            if k == "core" or (k == "mod" and toks[j + 1]["w"] == "switch") or toks[j + 1]["w"] == "switchland":
                j += 1; last = j; gap = 0
            elif k == "mod":       # a trailing "right"/"left" ("right here") is not part of the call
                break
            elif toks[j + 1]["w"] in _FILLER and gap < max_filler:
                j += 1; gap += 1
            else:
                break
        span = toks[i:last + 1]
        text = " ".join(x["w"] for x in span)
        cores = [x for x in span if _word_kind(x["w"]) == "core"]
        only_number = cores and all(x["w"] in _SPIN_WORDS for x in cores) and len(cores) == 1 \
            and not any(x["w"] in ("switch",) for x in span)
        trig = i > 0 and toks[i - 1]["w"] in _TRIGGER or (i > 1 and toks[i - 2]["w"] in _TRIGGER)
        comps = parse_call(text) if cores else None
        if comps is None and only_number and trig:
            comps = parse_call(text + " flat")   # "a nine" -> flat 900
        if comps is not None and (not only_number or trig):
            calls.append({"text": text, "start": span[0]["start"], "end": span[-1]["end"],
                          "components": comps.to_dict()})
        i = last + 1
    return calls


def taxonomy_json() -> dict:
    return {
        "heads": {k: list(v) for k, v in HEADS.items()},
        "naming": NAMING,
        "grab_labels": GRAB_LABEL,
    }
