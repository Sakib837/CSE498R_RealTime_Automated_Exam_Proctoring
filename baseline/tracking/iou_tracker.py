"""IoU-based multi-person tracker (Tran et al. Paper 5, threshold 0.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class PersonTrack:
    """Persistent person track with stable desk ROI."""

    track_id: int
    bbox: np.ndarray
    confidence: float = 1.0
    age: int = 0
    hits: int = 1
    desk_polygon: Optional[np.ndarray] = None
    history: List[np.ndarray] = field(default_factory=list)

    def update(self, bbox: np.ndarray, confidence: float = 1.0) -> None:
        self.bbox = bbox.copy()
        self.confidence = confidence
        self.age = 0
        self.hits += 1
        self.history.append(bbox.copy())
        if len(self.history) > 120:
            self.history.pop(0)


class IoUTracker:
    """Greedy IoU association tracker for person bounding boxes."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        max_age: int = 30,
        min_hits: int = 1,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[PersonTrack] = []
        self._next_id = 1

    def update(
        self,
        detections: List[Tuple[np.ndarray, float]],
    ) -> List[PersonTrack]:
        """
        Args:
            detections: list of (bbox [x1,y1,x2,y2], confidence)

        Returns:
            Active tracks updated this frame (age == 0).
        """
        for track in self.tracks:
            track.age += 1

        if not detections:
            self.tracks = [t for t in self.tracks if t.age <= self.max_age]
            return [t for t in self.tracks if t.age == 0 and t.hits >= self.min_hits]

        unmatched = set(range(len(detections)))

        for track in self.tracks:
            best_iou = 0.0
            best_j: Optional[int] = None
            for j in unmatched:
                iou = box_iou(track.bbox, detections[j][0])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j is not None and best_iou >= self.iou_threshold:
                bbox, conf = detections[best_j]
                track.update(bbox, conf)
                unmatched.discard(best_j)

        for j in unmatched:
            bbox, conf = detections[j]
            track = PersonTrack(
                track_id=self._next_id,
                bbox=bbox.copy(),
                confidence=conf,
            )
            track.history.append(bbox.copy())
            self.tracks.append(track)
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        return [t for t in self.tracks if t.age == 0 and t.hits >= self.min_hits]

    def active_track_ids(self) -> List[int]:
        return [t.track_id for t in self.tracks if t.age == 0]
