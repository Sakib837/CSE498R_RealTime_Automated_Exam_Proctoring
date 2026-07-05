"""MediaPipe upper-body pose estimation (Tasks API, mediapipe >= 0.10)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from baseline.pose.head_pose import HeadPose, estimate_head_pose

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_CACHE = Path(__file__).resolve().parent / "pose_landmarker_lite.task"


@dataclass
class PoseEstimate:
    """Upper-body landmarks for one detected person region."""

    person_id: int
    landmarks: np.ndarray  # (33, 3) normalized x,y,visibility
    image_landmarks: np.ndarray  # (33, 2) pixel coords
    head_pose: Optional[HeadPose]
    bbox: np.ndarray


LEFT_WRIST = 15
RIGHT_WRIST = 16


def _ensure_model() -> Path:
    if MODEL_CACHE.exists() and MODEL_CACHE.stat().st_size > 1_000_000:
        return MODEL_CACHE
    MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose model to {MODEL_CACHE} ...")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, open(MODEL_CACHE, "wb") as out:
        out.write(resp.read())
    size = MODEL_CACHE.stat().st_size
    if size < 1_000_000:
        MODEL_CACHE.unlink(missing_ok=True)
        raise RuntimeError(f"Pose model download failed or truncated ({size} bytes)")
    return MODEL_CACHE


class PoseEstimator:
    """MediaPipe Pose Landmarker wrapper with per-person ROI association."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ) -> None:
        del model_complexity  # lite/full/heavy chosen via model file
        model_path = _ensure_model()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def estimate(self, frame: np.ndarray, workspaces: list) -> List[PoseEstimate]:
        """Estimate pose per workspace ROI (Phase C multi-person)."""
        if not workspaces:
            return self._estimate_full_frame(frame, person_id=0)

        estimates: List[PoseEstimate] = []
        for ws in workspaces:
            pose = self._estimate_roi(frame, ws.bbox, person_id=ws.person_id)
            if pose is not None:
                estimates.append(pose)
        return estimates

    def _estimate_full_frame(self, frame: np.ndarray, person_id: int) -> List[PoseEstimate]:
        h, w = frame.shape[:2]
        lm_list = self._detect_landmarks(frame)
        if lm_list is None:
            return []

        norm, pixels = _landmarks_to_arrays(lm_list, w, h)
        head_pose = estimate_head_pose(lm_list, w, h)
        bbox = _landmark_bbox(pixels)
        return [
            PoseEstimate(
                person_id=person_id,
                landmarks=norm,
                image_landmarks=pixels,
                head_pose=head_pose,
                bbox=bbox,
            )
        ]

    def _estimate_roi(
        self, frame: np.ndarray, bbox: np.ndarray, person_id: int
    ) -> Optional[PoseEstimate]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)
        pad_x = int(0.1 * (x2 - x1))
        pad_y = int(0.1 * (y2 - y1))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        lm_list = self._detect_landmarks(crop)
        if lm_list is None:
            return None

        cw, ch = x2 - x1, y2 - y1
        norm, pixels_local = _landmarks_to_arrays(lm_list, cw, ch)
        pixels = pixels_local.copy()
        pixels[:, 0] += x1
        pixels[:, 1] += y1
        head_pose = estimate_head_pose(lm_list, cw, ch)
        return PoseEstimate(
            person_id=person_id,
            landmarks=norm,
            image_landmarks=pixels,
            head_pose=head_pose,
            bbox=bbox,
        )

    def _detect_landmarks(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]


def _landmarks_to_arrays(lm_list, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    norm = np.array([[p.x, p.y, p.visibility] for p in lm_list], dtype=np.float32)
    pixels = np.array([[p.x * w, p.y * h] for p in lm_list], dtype=np.float32)
    return norm, pixels


def _landmark_bbox(pixels: np.ndarray) -> np.ndarray:
    xs = pixels[:, 0]
    ys = pixels[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
