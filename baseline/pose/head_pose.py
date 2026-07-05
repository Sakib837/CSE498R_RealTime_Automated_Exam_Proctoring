"""Head-pose estimation via solvePnP on MediaPipe pose landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ],
    dtype=np.float64,
)

_NOSE = 0
_LEFT_EYE = 2
_RIGHT_EYE = 5
_LEFT_EAR = 7
_RIGHT_EAR = 8
_LEFT_MOUTH = 9
_RIGHT_MOUTH = 10


@dataclass
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    confidence: float


def _lm_xy(landmark, w: int, h: int) -> Tuple[float, float]:
    return landmark.x * w, landmark.y * h


def estimate_head_pose(landmarks: Sequence, frame_w: int, frame_h: int) -> Optional[HeadPose]:
    """Estimate head orientation using solvePnP on upper-body face-proxy landmarks."""
    if len(landmarks) < 11:
        return None

    try:
        image_points = np.array(
            [
                _lm_xy(landmarks[_NOSE], frame_w, frame_h),
                _lm_xy(landmarks[_LEFT_EAR], frame_w, frame_h),
                _lm_xy(landmarks[_LEFT_EYE], frame_w, frame_h),
                _lm_xy(landmarks[_RIGHT_EYE], frame_w, frame_h),
                _lm_xy(landmarks[_LEFT_MOUTH], frame_w, frame_h),
                _lm_xy(landmarks[_RIGHT_MOUTH], frame_w, frame_h),
            ],
            dtype=np.float64,
        )
    except (IndexError, AttributeError):
        return None

    focal = frame_w
    center = (frame_w / 2.0, frame_h / 2.0)
    camera_matrix = np.array(
        [[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, _ = cv2.solvePnP(
        _MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rot_mat, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = _rotation_matrix_to_euler(rot_mat)

    vis = [landmarks[_NOSE].visibility, landmarks[_LEFT_EYE].visibility, landmarks[_RIGHT_EYE].visibility]
    confidence = float(np.clip(np.mean(vis), 0.0, 1.0))

    return HeadPose(
        yaw_deg=float(yaw),
        pitch_deg=float(pitch),
        roll_deg=float(roll),
        confidence=confidence,
    )


def _rotation_matrix_to_euler(r: np.ndarray) -> Tuple[float, float, float]:
    sy = np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy >= 1e-6:
        pitch = np.arctan2(-r[2, 0], sy)
        yaw = np.arctan2(r[1, 0], r[0, 0])
        roll = np.arctan2(r[2, 1], r[2, 2])
    else:
        pitch = np.arctan2(-r[2, 0], sy)
        yaw = np.arctan2(-r[0, 1], r[1, 1])
        roll = 0.0
    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)
