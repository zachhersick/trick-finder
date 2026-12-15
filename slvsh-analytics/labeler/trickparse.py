"""Trick label (or SLVSH overlay shorthand) -> components for the analytics schema.

Standard library only; does not import trickfinder. The result only *pre-fills*
the labeler's form: a person checks and edits it before saving.

Rules, matching schema.sql:
  * Unknown stays None. Nothing is defaulted ("double 1080" keeps axis None).
  * Spins are any number of degrees (a cork 4 is 450).
  * Grabs are a list, each with an optional hand (lead / trail / same / opposite).
  * Modifiers (tail tap, nose drag, head down, blender ...) are a list.
  * Words it can't place come back in `unplaced`, so the form can show them.

    >>> parse("SW DUB 9")["takeoff"], parse("SW DUB 9")["inversions"], parse("SW DUB 9")["axis"]
    ('switch', 2, None)
"""

from __future__ import annotations

import re

# Overlay number -> degrees. Short forms first, full degrees are read as-is.
SHORT_SPIN = {"1": 180, "3": 360, "4": 450, "5": 540, "7": 720, "9": 900, "10": 1080,
              "12": 1260, "14": 1440, "16": 1620, "18": 1800, "19": 1980}
WORD_SPIN = {"one": 180, "three": 360, "five": 540, "seven": 720, "nine": 900, "ten": 1080,
             "twelve": 1260, "fourteen": 1440}
AXES = {"cork": "cork", "bio": "bio", "rodeo": "rodeo", "misty": "misty", "mork": "mork",
        "flat": "flat", "backflip": "backflip", "frontflip": "frontflip", "lincoln": "lincoln"}
MULT = {"dub": 2, "double": 2, "trip": 3, "triple": 3, "quad": 4}
GRABS = {"japan": "japan", "mute": "mute", "safety": "safety", "tail": "tail", "critical": "critical",
         "blunt": "blunt", "octo": "octo", "octograb": "octo", "nose": "nose", "crotch": "crotch",
         "stale": "stale", "melon": "melon", "taipan": "taipan", "truckdriver": "truck driver",
         "liukang": "liu kang", "seatbelt": "seatbelt", "screamin": "screamin seaman"}
HANDS = {"lead": "lead", "trail": "trail", "same": "same", "opposite": "opposite"}
# Multi-word phrases, matched before single words. Value: (kind, value, display name).
PHRASES = [
    (r"\bhead\s*down\b|\bhd\b", ("modifier", "head down", "Head Down")),
    (r"\btips?\s*down\b", ("modifier", "tips down", "Tips Down")),
    (r"\btail\s*tap\b", ("modifier", "tail tap", "Tail Tap")),
    (r"\bnose\s*tap\b", ("modifier", "nose tap", "Nose Tap")),
    (r"\bnose\s*drag\b", ("modifier", "nose drag", "Nose Drag")),
    (r"\btail\s*drag\b", ("modifier", "tail drag", "Tail Drag")),
    (r"\bnose\s*butter\b|\bnb(?=\d|\b)", ("butter", "nose butter", "Nose Butter")),
    (r"\btail\s*butter\b|\btb(?=\d|\b)", ("butter", "tail butter", "Tail Butter")),
    (r"\bliu\s*kang\b", ("grab", "liu kang", "Liu Kang")),
    (r"\btruck\s*driver\b", ("grab", "truck driver", "Truck Driver")),
    (r"\bback\s*flip\b|\bbackie\b", ("axis", "backflip", "Backflip")),
    (r"\bfront\s*flip\b", ("axis", "frontflip", "Frontflip")),
    (r"\bany\s*axis\b", ("anyaxis", None, "Any Axis")),
    (r"\bto\s*switch\b", ("landing", "switch", "To Switch")),
]
MODIFIER_WORDS = {"blender": "blender", "swerve": "swerve", "zero": "zero spin", "rewind": "rewind",
                  "shifty": "shifty", "lazy": "lazy"}
RAIL_WORDS = {"rail", "box", "jib", "on", "off", "un"}
FILLER = {"a", "an", "the", "with", "grab", "spin", "and", "to", "of"}


def _tokens(text: str) -> list[str]:
    s = text.lower().replace("’", "'")
    s = re.sub(r"[,;/+]", " ", s)
    # Split glued shorthand: "SWBIO" -> "sw bio", "R7" -> "r 7", "NB5" -> "nb 5", "B3S" stays.
    # Only before trick words, so "swerve" stays whole.
    s = re.sub(r"\bsw(?=(bio|cork|rodeo|misty|mork|dub|double|trip|triple|flat|back|front|\d))", "sw ", s)
    s = re.sub(r"\b([lr])(\d+)\b", r"\1 \2", s)
    s = re.sub(r"\b(nb|tb)(\d+)\b", r"\1 \2", s)
    return s.split()


def parse(text: str) -> dict:
    """Label text -> {name, feature_type, takeoff, direction, spin_degrees, axis,
    inversions, landing, grabs: [{grab, hand}], modifiers: [{modifier}],
    definition_status, unplaced: [words], notes}."""
    out = {"feature_type": None, "takeoff": None, "direction": None, "spin_degrees": None,
           "axis": None, "inversions": None, "landing": None, "grabs": [], "modifiers": [],
           "unplaced": [], "notes": None}
    s = " ".join(_tokens(text))
    name_parts: list[tuple[int, str]] = []   # (position in s, display word) to keep word order
    butter = False

    for pat, (kind, value, label) in PHRASES:
        for m in list(re.finditer(pat, s)):
            name_parts.append((m.start(), label))
            if kind == "modifier":
                out["modifiers"].append({"modifier": value})
            elif kind == "butter":
                butter = True
                out["modifiers"].append({"modifier": value})
            elif kind == "grab":
                out["grabs"].append({"grab": value, "hand": None, "_at": m.start()})
            elif kind == "axis":
                out["axis"] = value
            elif kind == "anyaxis":
                out["notes"] = "any axis allowed"
            elif kind == "landing":
                out["landing"] = value
        s = re.sub(pat, lambda m: " " * len(m.group(0)), s)

    pending_hand = None
    seen_trick = bool(out["axis"] or out["modifiers"] or out["grabs"])
    for m in re.finditer(r"\S+", s):
        w, at = m.group(0).strip("'"), m.start()
        if not w:
            continue
        if w in ("sw", "switch"):
            if seen_trick and out["takeoff"] is not None:
                out["landing"] = "switch"
            else:
                out["takeoff"] = "switch"
            name_parts.append((at, "Switch"))
        elif w in ("l", "left", "r", "right"):
            out["direction"] = "left" if w[0] == "l" else "right"
            name_parts.append((at, out["direction"].title()))
        elif w in MULT:
            out["inversions"] = MULT[w]
            name_parts.append((at, {2: "Double", 3: "Triple", 4: "Quad"}[MULT[w]]))
            seen_trick = True
        elif w in ("back", "front"):          # overlay shorthand: "DUB BACK" = double backflip
            out["axis"] = w + "flip"
            name_parts.append((at, w.title() + "flip"))
            seen_trick = True
        elif w in AXES:
            out["axis"] = AXES[w]
            name_parts.append((at, w.title()))
            seen_trick = True
        elif w.isdigit() and (w in SHORT_SPIN or int(w) >= 180):
            deg = SHORT_SPIN.get(w, int(w))
            if out["spin_degrees"] is None:
                out["spin_degrees"] = deg
            name_parts.append((at, str(deg)))
            seen_trick = True
        elif w in WORD_SPIN:
            out["spin_degrees"] = WORD_SPIN[w]
            name_parts.append((at, str(WORD_SPIN[w])))
            seen_trick = True
        elif w in HANDS:
            pending_hand = HANDS[w]
            name_parts.append((at, w.title()))
        elif w in GRABS:
            out["grabs"].append({"grab": GRABS[w], "hand": pending_hand, "_at": at})
            pending_hand = None
            name_parts.append((at, GRABS[w].title()))
            seen_trick = True
        elif w in MODIFIER_WORDS:
            out["modifiers"].append({"modifier": MODIFIER_WORDS[w]})
            name_parts.append((at, w.title()))
            seen_trick = True
        elif w in ("gap",):
            name_parts.append((at, "Gap"))
        elif w in RAIL_WORDS:
            out["feature_type"] = "rail"
            name_parts.append((at, w.upper() if w == "un" else w.title()))
        elif w in FILLER:
            continue
        else:
            out["unplaced"].append(w)
            name_parts.append((at, w.upper() if len(w) <= 3 else w.title()))

    # A hand word right before a phrase grab ("lead liu kang") belongs to it.
    if pending_hand and out["grabs"]:
        g = min((g for g in out["grabs"] if g["hand"] is None), key=lambda g: g["_at"], default=None)
        if g is not None:
            g["hand"] = pending_hand
    out["grabs"].sort(key=lambda g: g["_at"])
    for g in out["grabs"]:
        g.pop("_at", None)

    if out["axis"] in ("cork", "bio", "rodeo", "misty", "mork", "backflip", "frontflip", "lincoln") \
            and out["inversions"] is None:
        out["inversions"] = 1
    if out["axis"] == "flat":
        out["inversions"] = 0
    if out["feature_type"] is None:
        if butter and not (out["grabs"] or out["axis"] or out["inversions"]):
            out["feature_type"] = None      # a butter could be on a jump or on flat: don't guess
        elif out["axis"] or out["inversions"] or out["grabs"]:
            out["feature_type"] = "jump"
    has_components = any(out[k] is not None for k in
                         ("takeoff", "direction", "spin_degrees", "axis", "inversions")) \
        or out["grabs"] or out["modifiers"]
    out["definition_status"] = "partial" if has_components else "raw"
    out["name"] = " ".join(p for _, p in sorted(name_parts)).strip() or text.strip()
    return out


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(parse(" ".join(sys.argv[1:])), indent=2))
