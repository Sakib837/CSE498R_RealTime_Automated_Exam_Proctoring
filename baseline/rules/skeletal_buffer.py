"""Ring buffer for skeletal sequences — ST-GCN hook (Phase D)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np

from baseline.pose.pose_estimator import PoseEstimate


class SkeletalSequenceBuffer:
    """
    Accumulates per-person landmark sequences for future ST-GCN inference.

    Phase D will consume `get_sequence()` tensors instead of rule-only alerts.
    """

    def __init__(self, window_frames: int = 90, num_landmarks: int = 33, max_persons: int = 32) -> None:
        self.window_frames = window_frames
        self.num_landmarks = num_landmarks
        self.max_persons = max_persons
        self._buffers: Dict[int, Deque[np.ndarray]] = {}

    def update(self, poses: List[PoseEstimate]) -> None:
        active_ids = {pose.person_id for pose in poses}
        for pose in poses:
            buf = self._buffers.setdefault(
                pose.person_id,
                deque(maxlen=self.window_frames),
            )
            buf.append(pose.landmarks.copy())
        if len(self._buffers) > self.max_persons:
            stale = [pid for pid in self._buffers if pid not in active_ids]
            for pid in stale[: len(self._buffers) - self.max_persons]:
                self._buffers.pop(pid, None)

    def get_sequence(self, person_id: int) -> Optional[np.ndarray]:
        buf = self._buffers.get(person_id)
        if not buf:
            return None
        return np.stack(buf, axis=0)

    def person_ids(self) -> List[int]:
        return list(self._buffers.keys())
