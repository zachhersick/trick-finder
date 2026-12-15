"""2D pose estimation (YOLOX person detection + RTMPose Halpe-26, via rtmlib).

`detect_all` returns every person (up to k largest) with a pose; choosing the
skier is the tracker's job (inference/tracking.py).
"""

from __future__ import annotations

import numpy as np

from .keypoints import NUM_KP

# Same model URLs rtmlib uses for BodyWithFeet; weights are cached by rtmlib.
_MODES = {
    "lightweight": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        (416, 416),
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.zip",
        (192, 256),
    ),
    "balanced": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        (640, 640),
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
        (192, 256),
    ),
}


class PoseEstimator:
    def __init__(self, mode: str = "lightweight", device: str = "cpu",
                 det_score_thr: float = 0.4):
        from rtmlib import YOLOX, RTMPose

        det_url, det_size, pose_url, pose_size = _MODES[mode]
        self.det = YOLOX(det_url, model_input_size=det_size, score_thr=det_score_thr,
                         backend="onnxruntime", device=device)
        self.pose = RTMPose(pose_url, model_input_size=pose_size,
                            backend="onnxruntime", device=device)

    def detect_all(self, frame: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Pose for up to `k` largest people. Returns boxes [n,4], poses [n,26,3].
        Used for caching, so tracker changes never need pose re-runs."""
        boxes = np.asarray(self.det(frame), dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return boxes, np.zeros((0, NUM_KP, 3), np.float32)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-area)[:k]]
        kps, scores = self.pose(frame, bboxes=boxes.tolist())
        poses = np.concatenate([kps, np.clip(scores, 0, 1)[..., None]], axis=-1).astype(np.float32)
        return boxes, poses
