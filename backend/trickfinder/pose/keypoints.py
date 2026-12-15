"""Halpe-26 keypoint layout (what RTMPose body-with-feet outputs)."""

NAMES = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "head", "neck", "hip",
    "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel",
)
K = {n: i for i, n in enumerate(NAMES)}
NUM_KP = len(NAMES)

# Pairs to swap when mirroring left/right (augmentation).
FLIP_PAIRS = [
    (K[f"l_{p}"], K[f"r_{p}"])
    for p in ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee",
              "ankle", "big_toe", "small_toe", "heel")
]

EDGES = [
    ("head", "neck"), ("neck", "l_shoulder"), ("neck", "r_shoulder"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("neck", "hip"), ("hip", "l_hip"), ("hip", "r_hip"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("l_ankle", "l_big_toe"), ("l_ankle", "l_heel"),
    ("r_ankle", "r_big_toe"), ("r_ankle", "r_heel"),
    ("nose", "l_eye"), ("nose", "r_eye"),
]
EDGE_IDX = [(K[a], K[b]) for a, b in EDGES]
