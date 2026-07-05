"""Bridge YOLO person detections to persistent tracks with desk ROIs."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from baseline.detection.yolo_detector import Detection, WorkspaceROI, _desk_polygon_from_person
from baseline.tracking.iou_tracker import IoUTracker, PersonTrack


class PersonTracker:
    """Phase C: IoU tracking over YOLO person boxes with stable workspace polygons."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        max_age: int = 30,
        desk_polygon_bottom_ratio: float = 0.55,
    ) -> None:
        self._tracker = IoUTracker(
            iou_threshold=iou_threshold,
            max_age=max_age,
        )
        self.desk_polygon_bottom_ratio = desk_polygon_bottom_ratio
        self._desk_polygons: dict[int, np.ndarray] = {}

    def update(
        self,
        persons: List[Detection],
        frame_shape: Tuple[int, int],
    ) -> Tuple[List[PersonTrack], List[WorkspaceROI]]:
        h, w = frame_shape
        detections = [(p.bbox, p.confidence) for p in persons]
        tracks = self._tracker.update(detections)

        workspaces: List[WorkspaceROI] = []
        for track in tracks:
            poly = _desk_polygon_from_person(
                track.bbox,
                h,
                w,
                bottom_ratio=self.desk_polygon_bottom_ratio,
            )
            if track.track_id in self._desk_polygons and track.hits > 3:
                prev = self._desk_polygons[track.track_id]
                poly = 0.7 * prev + 0.3 * poly
            self._desk_polygons[track.track_id] = poly
            track.desk_polygon = poly
            workspaces.append(
                WorkspaceROI(
                    person_id=track.track_id,
                    polygon=poly,
                    bbox=track.bbox,
                    confidence=track.confidence,
                )
            )

        active = {t.track_id for t in tracks}
        stale = [pid for pid in self._desk_polygons if pid not in active]
        for pid in stale:
            self._desk_polygons.pop(pid, None)

        return tracks, workspaces
