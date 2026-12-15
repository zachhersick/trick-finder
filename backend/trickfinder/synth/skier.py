"""Procedural skier: generate labelled 2D pose sequences of tricks.

Real labelled freeski footage is scarce, so this produces unlimited
perfectly-labelled Halpe-26 sequences by posing a 3D stick skier, spinning and
flipping it through the air, and projecting it through a random camera.
Used for (1) unit tests of the heuristic predictor and (2) pretraining the
temporal model before fine-tuning on real clips.

Frames: world X = travel direction, Y = up. Body frame: x = skier's left,
y = up, z = facing direction. "Left" spin = positive yaw seen from above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..pose.keypoints import FLIP_PAIRS, K, NAMES, NUM_KP
from ..taxonomy import AXES, GRABS, TrickComponents

# --- Body poses (body frame, metres) ---------------------------------------
_UPPER = {
    "nose": (0, 1.60, 0.10), "l_eye": (0.035, 1.64, 0.08), "r_eye": (-0.035, 1.64, 0.08),
    "l_ear": (0.075, 1.61, 0.0), "r_ear": (-0.075, 1.61, 0.0), "head": (0, 1.70, 0.0),
    "neck": (0, 1.46, 0.02), "l_shoulder": (0.19, 1.42, 0.02), "r_shoulder": (-0.19, 1.42, 0.02),
    "l_elbow": (0.27, 1.17, 0.12), "r_elbow": (-0.27, 1.17, 0.12),
    "l_wrist": (0.30, 1.00, 0.30), "r_wrist": (-0.30, 1.00, 0.30),
    "hip": (0, 0.96, -0.05), "l_hip": (0.10, 0.96, -0.05), "r_hip": (-0.10, 0.96, -0.05),
}
_LEGS_STAND = {"knee": (0.12, 0.55, 0.15), "ankle": (0.12, 0.12, 0.0)}
_LEGS_TUCK = {"knee": (0.13, 0.72, 0.32), "ankle": (0.13, 0.40, 0.05)}
_FOOT = {"big_toe": (-0.02, -0.08, 0.20), "small_toe": (0.04, -0.08, 0.17), "heel": (0.0, -0.08, -0.08)}

# Grab recipes: (hand side relative to grabbed foot, foot point, extra z offset,
# leg adjustment). "same" = hand on the grabbed ski's side, "cross" = across.
GRAB_RECIPES = {
    "japan": ("cross", "big_toe", 0.12, "japan"),
    "mute": ("cross", "big_toe", 0.10, None),
    "safety": ("same", "ankle", 0.0, None),
    "octo": ("cross", "ankle", 0.0, None),
    "nose": ("same", "big_toe", 0.45, "extend"),
    "tail": ("same", "heel", -0.20, None),
    "critical": ("cross", "heel", -0.15, None),
    "blunt": ("same", "heel", -0.45, None),
    "truck_driver": ("both", "big_toe", 0.20, "tuck"),
}

_ARM = 0.62
_INV_AXES = {  # inversion axis in body frame and sign of rotation
    "backflip": ((1, 0, 0), -1), "frontflip": ((1, 0, 0), 1),
    "cork": ((1, 0, -0.6), -1), "rodeo": ((1, 0, 0.8), -1),
    "bio": ((0.6, 0, 1), 1), "misty": ((1, 0, 0.8), 1),
}


@dataclass
class SynthClip:
    kp: np.ndarray        # [T, 26, 3] pixels + confidence
    fps: float
    width: int
    height: int
    components: TrickComponents | None   # None for negatives (no jump)
    air_start: int
    air_end: int
    cam: np.ndarray | None = None        # [T, 2, 3] frame -> stabilised coords (what CameraMotion estimates)
    kind: str = "jump"                    # jump | ride | carve | stand | butter | rail | roller

    @property
    def is_jump(self) -> bool:
        return self.components is not None

    @property
    def steps(self) -> np.ndarray:
        """Per-frame camera steps (frame -> previous frame), the form a live
        analyzer receives from CameraMotion."""
        st = np.zeros_like(self.cam)
        st[:, 0, 0] = st[:, 1, 1] = 1
        st[1:, :, 2] = self.cam[1:, :, 2] - self.cam[:-1, :, 2]
        return st


def _rot(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    x, y, z = a
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _body_pose(tuck: float, grab: str, grab_w: float, lead: int) -> np.ndarray:
    """Body-frame joints [26, 3]. lead=+1 grabs the left ski, -1 the right."""
    P = np.zeros((NUM_KP, 3))
    for n, v in _UPPER.items():
        P[K[n]] = v
    for side, sx in (("l", 1), ("r", -1)):
        for part in ("knee", "ankle"):
            a = np.array(_LEGS_STAND[part]); b = np.array(_LEGS_TUCK[part])
            v = a + tuck * (b - a)
            P[K[f"{side}_{part}"]] = (sx * v[0], v[1], v[2])
        for part, off in _FOOT.items():
            P[K[f"{side}_{part}"]] = P[K[f"{side}_ankle"]] + (sx * off[0], off[1], off[2])

    if grab == "none" or grab_w <= 0:
        return P
    hand_rel, point, dz, leg = GRAB_RECIPES[grab]
    foot_side = "l" if lead > 0 else "r"

    def move_leg(side, d):
        for part in ("knee", "ankle", "big_toe", "small_toe", "heel"):
            w = 0.5 if part == "knee" else 1.0
            P[K[f"{side}_{part}"]] += grab_w * w * np.asarray(d)

    if leg == "japan":
        move_leg(foot_side, (0.0, 0.25, -0.30))
    elif leg == "extend":
        move_leg(foot_side, (0.0, 0.10, 0.35))
    elif leg == "tuck":
        move_leg("l", (0, 0.12, 0.05)); move_leg("r", (0, 0.12, 0.05))

    if hand_rel == "both":
        jobs = [("l", "l"), ("r", "r")]
    else:
        hand = foot_side if hand_rel == "same" else ("r" if foot_side == "l" else "l")
        jobs = [(hand, foot_side)]
    upper = [K[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "head",
                            "neck", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")]
    # Grabbing = bend at the waist (pitch forward) and pull the feet up.
    hip = P[K["hip"]].copy()
    pitch = _rot((1, 0, 0), np.deg2rad(55) * grab_w)
    for i in upper:
        P[i] = (P[i] - hip) @ pitch.T + hip
    for side in ("l", "r"):
        move_leg(side, (0.0, 0.12, 0.0))
    for hand, fs in jobs:
        tgt = P[K[f"{fs}_{point}"]] + np.array([0.0, 0.03, dz])
        if point == "ankle":
            tgt = tgt + np.array([0.06 * (1 if fs == "l" else -1), 0, 0])
        sh = P[K[f"{hand}_shoulder"]]
        reach = np.linalg.norm(tgt - sh)
        if reach > _ARM:  # lean a little further towards the grab
            shift = (tgt - sh) / reach * min(reach - _ARM, 0.15) * grab_w
            for i in upper:
                P[i] += shift / len(jobs)
        sh = P[K[f"{hand}_shoulder"]]
        wrist = P[K[f"{hand}_wrist"]] * (1 - grab_w) + tgt * grab_w
        hsx = 1 if hand == "l" else -1
        P[K[f"{hand}_wrist"]] = wrist
        P[K[f"{hand}_elbow"]] = (sh + wrist) / 2 + np.array([0.10 * hsx, 0.05, 0.0])
    return P


def sample_components(rng: np.random.Generator) -> TrickComponents:
    axis = rng.choice(AXES, p=[0.45, 0.28, 0.06, 0.06, 0.05, 0.08, 0.02])
    if axis == "flat":
        inv = 0
        spin = int(rng.choice([0, 180, 360, 540, 720, 900, 1080, 1260, 1440],
                              p=[.08, .10, .2, .17, .17, .1, .1, .05, .03]))
    elif axis in ("backflip", "frontflip"):
        inv = int(rng.choice([1, 2], p=[.8, .2]))
        spin = int(rng.choice([0, 360], p=[.85, .15]))
    else:
        inv = int(rng.choice([1, 2, 3], p=[.5, .4, .1])) if axis == "cork" else int(rng.choice([1, 2], p=[.75, .25]))
        lo = {1: 360, 2: 900, 3: 1260}[inv] if axis == "cork" else (540 if axis == "rodeo" else 360)
        choices = [s for s in range(lo, 1981, 180) if s <= lo + 720]
        spin = int(rng.choice(choices))
    grab = "none" if rng.random() < 0.25 else str(rng.choice(GRABS[1:]))
    if axis == "flat" and spin == 0 and grab == "none":
        grab = "mute"
    return TrickComponents(
        takeoff="switch" if rng.random() < 0.3 else "forward",
        axis=str(axis), inversions=inv, spin=spin,
        direction=str(rng.choice(["left", "right"])) if spin else "unknown",
        grab=grab,
    ).normalized()


def generate(components: TrickComponents | None = None, seed: int | None = None,
             fps: float | None = None, noise: float = 1.0,
             lr_swap_prob: float = 0.03, width: int = 1280, height: int = 720) -> SynthClip:
    rng = np.random.default_rng(seed)
    c = (components or sample_components(rng)).normalized()
    fps = fps or float(rng.choice([24, 25, 30, 30, 60]))

    air_T = 0.9 + 0.22 * c.spin / 360 + 0.3 * c.inversions + rng.uniform(-0.1, 0.3)
    approach_T = rng.uniform(0.6, 1.2)
    land_T = rng.uniform(0.6, 1.0)
    n_app, n_air, n_land = (int(round(x * fps)) for x in (approach_T, air_T, land_T))
    T = n_app + n_air + n_land
    t = np.arange(T) / fps
    air_start, air_end = n_app, n_app + n_air

    speed = rng.uniform(9, 15)
    lead = int(rng.choice([1, -1]))
    g0, g1 = sorted(rng.uniform(0.15, 0.85, size=2))
    if g1 - g0 < 0.3:
        g0, g1 = max(0.1, g0 - 0.15), min(0.9, g1 + 0.15)
    yaw_sign = 1 if c.direction == "left" else -1
    inv_axis, inv_sign = _INV_AXES.get(c.axis, ((1, 0, 0), 0))

    # body -> world: left -> -Z, up -> Y, facing -> +X (travel direction)
    R0 = np.stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]], axis=1).astype(np.float64)
    stance = _rot((0, 1, 0), np.pi) if c.takeoff == "switch" else np.eye(3)

    world = np.zeros((T, NUM_KP, 3))
    vy = 9.81 * air_T / 2 + rng.uniform(-0.5, 1.5)
    for i in range(T):
        if i < air_start:
            u = 0.0
            pos = np.array([-speed * (air_start - i) / fps, 1.5 * i / max(air_start, 1), 0])
            tuck, gw = 0.15, 0.0
        elif i < air_end:
            ta = (i - air_start) / fps
            u = (i - air_start) / max(n_air - 1, 1)
            pos = np.array([speed * ta, 1.5 + vy * ta - 4.9 * ta * ta, 0])
            tuck = 0.3 + 0.7 * min(1, 4 * u, 4 * (1 - u))
            gw = float(_smoothstep((u - g0) / 0.12) * _smoothstep((g1 - u) / 0.12))
        else:
            u = 1.0
            tl = (i - air_end) / fps
            pos = np.array([speed * (air_T + tl), 1.5 + vy * air_T - 4.9 * air_T ** 2, 0])
            tuck, gw = 0.35, 0.0
        body = _body_pose(tuck, c.grab, gw, lead)
        su = _smoothstep(u)
        yaw = yaw_sign * np.deg2rad(c.spin) * su
        inv = inv_sign * 2 * np.pi * c.inversions * su
        R = R0 @ stance @ _rot((0, 1, 0), yaw) @ (_rot(inv_axis, inv) if inv_sign else np.eye(3))
        centre = np.array([0, 0.9, 0])
        world[i] = (body - centre) @ R.T + centre + pos

    mid = world[(air_start + air_end) // 2, K["hip"]]
    kp, cam = _project(world, mid, rng, noise, lr_swap_prob, width, height)
    return SynthClip(kp, fps, width, height, c, air_start, air_end, cam, "jump")


def _project(world: np.ndarray, mid: np.ndarray, rng: np.random.Generator, noise: float,
             lr_swap_prob: float, width: int, height: int,
             skier_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random camera (side-on mostly, 60% panning) -> 2D keypoints + camera motion."""
    T = len(world)
    # Mostly side-on (either side of the jump), sometimes from behind.
    az = np.deg2rad(rng.choice([rng.uniform(50, 130), rng.uniform(-130, -50), rng.uniform(150, 210)],
                               p=[0.45, 0.45, 0.10]))
    dist = rng.uniform(12, 45)
    cam_pos = mid + np.array([np.cos(az) * dist, rng.uniform(-2, 4), np.sin(az) * dist])
    skier_px = skier_px or rng.uniform(90, 320)
    f = skier_px * dist / 1.8
    pan = rng.random() < 0.6
    ref = mid - np.array([0, 0.9, 0])  # a fixed point on the snow, stands in for background texture
    kp = np.zeros((T, NUM_KP, 3), dtype=np.float32)
    ref_px = np.zeros((T, 2))
    for i in range(T):
        target = world[i, K["hip"]] if pan else mid
        fwd = target - cam_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rel = world[i] - cam_pos
        depth = rel @ fwd
        kp[i, :, 0] = f * (rel @ right) / depth + width / 2
        kp[i, :, 1] = -f * (rel @ up) / depth + height / 2
        r = ref - cam_pos
        ref_px[i] = (f * (r @ right) / (r @ fwd) + width / 2, -f * (r @ up) / (r @ fwd) + height / 2)
        # Facing away from camera -> face keypoints unreliable, like real models.
        facing = (world[i, K["nose"]] - world[i, K["head"]])
        face_vis = float(np.dot(facing, -rel[K["head"]]) > 0)
        conf = rng.uniform(0.7, 0.95, NUM_KP)
        for n in ("nose", "l_eye", "r_eye"):
            conf[K[n]] = 0.85 if face_vis else rng.uniform(0.05, 0.3)
        kp[i, :, 2] = conf
    # Camera motion as a pure translation that keeps the background point still,
    # plus estimation noise (real stabilisation is not perfect).
    shift = ref_px[0] - ref_px + rng.normal(0, 0.6 * noise, size=(T, 2)).cumsum(0) * 0.3
    cam = np.zeros((T, 2, 3), np.float32)
    cam[:, 0, 0] = cam[:, 1, 1] = 1
    cam[:, :, 2] = shift

    sigma = noise * 0.008 * skier_px
    kp[:, :, :2] += rng.normal(0, sigma, size=(T, NUM_KP, 2))
    drop = rng.random((T, NUM_KP)) < 0.03 * noise
    kp[drop, 2] = rng.uniform(0.0, 0.25, size=drop.sum())
    kp[drop, :2] += rng.normal(0, 0.1 * skier_px, size=(drop.sum(), 2))
    for i in range(T):
        if rng.random() < lr_swap_prob:
            for a, b in FLIP_PAIRS:
                kp[i, [a, b]] = kp[i, [b, a]]
    return kp, cam


NEGATIVE_KINDS = ("ride", "carve", "stand", "butter", "rail", "roller")


def generate_negative(kind: str | None = None, seed: int | None = None, fps: float | None = None,
                      noise: float = 1.0, lr_swap_prob: float = 0.03,
                      width: int = 1280, height: int = 720) -> SynthClip:
    """Footage with no jump: riding, carving, standing around, ground spins
    (butters), rail slides with a small hop on, and rollers."""
    rng = np.random.default_rng(seed)
    kind = kind or str(rng.choice(NEGATIVE_KINDS, p=[0.15, 0.15, 0.15, 0.1, 0.35, 0.1]))
    fps = fps or float(rng.choice([24, 25, 30, 30, 60]))
    dur = rng.uniform(2.5, 5.0)
    T = int(dur * fps)
    t = np.arange(T) / fps
    R0 = np.stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]], axis=1).astype(np.float64)
    stance = _rot((0, 1, 0), np.pi) if rng.random() < 0.3 else np.eye(3)
    speed = {"stand": rng.uniform(0, 0.6)}.get(kind, rng.uniform(4, 13))
    slope = rng.uniform(0.0, 0.35)  # metres down per metre along
    world = np.zeros((T, NUM_KP, 3))
    lead = int(rng.choice([1, -1]))
    # Per-clip parameters, drawn once.
    w_carve = rng.uniform(0.6, 1.4)
    carve_amp = np.deg2rad(rng.uniform(40, 75))
    t0 = rng.uniform(0.5, max(0.6, dur - 1.6))
    turns_around = rng.random() < 0.5
    butter_spin = np.deg2rad(rng.choice([180, 360]))
    # Rail/box jib: a real (short) ballistic pop onto the feature, a straight
    # slide along it, then a drop off the end. Sideways (rail) or straight (box).
    pop_T = rng.uniform(0.25, 0.45)
    rail_h = rng.uniform(0.3, 1.0)
    rail_on = t0 + pop_T
    rail_off = rail_on + rng.uniform(0.8, 2.0)
    rail_yaw = np.deg2rad(90) if rng.random() < 0.6 else 0.0
    rail_drop = rng.uniform(0.25, 0.45)
    bump_len = rng.uniform(4.0, 8.0)
    # Keep the crest's downward acceleration under ~0.7 g, or the skier would
    # genuinely leave the snow (that would be a jump, not a negative).
    k = 2 * np.pi / bump_len
    bump_h = min(rng.uniform(0.3, 0.9), 0.7 * 9.81 / (0.5 * k * k * max(speed, 1.0) ** 2))
    for i, ti in enumerate(t):
        x = speed * ti
        y = -slope * x
        yaw, tuck, lean = 0.0, 0.15, 0.0
        if kind == "carve":
            yaw = carve_amp * np.sin(2 * np.pi * w_carve * ti)
            lean = 0.35 * np.sin(2 * np.pi * w_carve * ti)
            tuck = 0.25
        elif kind == "stand":
            # Shuffle around, sometimes turn to face another way.
            yaw = np.pi * _smoothstep((ti - t0) / 1.5) if turns_around else 0.2 * np.sin(ti)
            tuck = 0.05
        elif kind == "butter":
            yaw = butter_spin * _smoothstep((ti - t0) / 1.2)
            tuck = 0.35
        elif kind == "rail":
            base = -slope * x
            if t0 <= ti < rail_on:          # pop: ballistic from snow up onto the rail
                u = ti - t0
                vy0 = (rail_h + 4.9 * pop_T ** 2) / pop_T
                y = base + vy0 * u - 4.9 * u * u
            elif rail_on <= ti < rail_off:  # slide: straight line along the feature
                y = base + rail_h - 0.1 * (ti - rail_on)
            elif rail_off <= ti < rail_off + rail_drop:
                u = ti - rail_off
                h0 = rail_h - 0.1 * (rail_off - rail_on)
                y = base + h0 + 1.0 * u - 4.9 * u * u
                y = max(y, base)
            yaw = rail_yaw * _smoothstep((ti - t0) / max(pop_T, 0.1)) * (ti <= rail_off + 0.15)
            tuck = 0.3
        elif kind == "roller":
            # Terrain bump the skier rides over without leaving the snow.
            u = (x - speed * t0) / bump_len
            y = -slope * x + bump_h * 0.5 * (1 - np.cos(2 * np.pi * np.clip(u, 0, 1)))
            tuck = 0.3
        body = _body_pose(tuck, "none", 0.0, lead)
        # pole plants / arm waving
        body[K["l_wrist"]] += (0, 0.15 * np.sin(5 * ti), 0.1 * np.sin(3 * ti))
        body[K["r_wrist"]] += (0, 0.15 * np.cos(4 * ti), 0.1 * np.cos(3 * ti))
        R = R0 @ stance @ _rot((0, 1, 0), yaw) @ _rot((0, 0, 1), lean)
        centre = np.array([0, 0.9, 0])
        world[i] = (body - centre) @ R.T + centre + np.array([x, y, 0])
    mid = world[T // 2, K["hip"]]
    kp, cam = _project(world, mid, rng, noise, lr_swap_prob, width, height)
    if kind == "rail":   # where an air detector would fire: around the pop
        a = max(0, int((t0 - rng.uniform(0.0, 0.2)) * fps))
        b = min(T, int((rail_on + rng.uniform(0.1, 0.6)) * fps))
    else:
        a = int(rng.integers(0, max(1, T - int(0.8 * fps))))
        b = min(T, a + int(rng.uniform(0.6, 2.0) * fps))
    return SynthClip(kp, fps, width, height, None, a, b, cam, kind)


__all__ = ["SynthClip", "generate", "generate_negative", "sample_components", "NAMES", "GRAB_RECIPES", "NEGATIVE_KINDS"]
