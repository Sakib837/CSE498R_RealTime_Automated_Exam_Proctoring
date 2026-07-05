"""Lightweight YOLO workspace segmentation and object detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from baseline.validation import validate_model_name

# COCO indices for proctoring-relevant classes
COCO_PERSON = 0
COCO_PHONE = 67
COCO_BOOK = 73
COCO_LAPTOP = 63

OBJECT_CLASS_MAP = {
    COCO_PHONE: "phone",
    COCO_BOOK: "paper",
    COCO_LAPTOP: "laptop",
}


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class WorkspaceROI:
    """Per-person desk/workspace polygon in image coordinates."""

    person_id: int
    polygon: np.ndarray  # (N, 2) float32
    bbox: np.ndarray
    confidence: float = 1.0


def _desk_polygon_from_person(
    bbox: np.ndarray, frame_h: int, frame_w: int, bottom_ratio: float = 0.55
) -> np.ndarray:
    """Infer a desk polygon below/around a person bounding box."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    desk_top = y1 + (1.0 - bottom_ratio) * (y2 - y1)
    desk_bottom = min(frame_h - 1, y2 + 0.25 * (y2 - y1))
    half_w = 0.6 * (x2 - x1)
    left = max(0.0, cx - half_w)
    right = min(frame_w - 1, cx + half_w)
    return np.array(
        [
            [left, desk_top],
            [right, desk_top],
            [right, desk_bottom],
            [left, desk_bottom],
        ],
        dtype=np.float32,
    )


_ALLOWED_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})


class YoloDetector:
    """YOLOv8 wrapper for person workspace ROIs and prohibited-object cues."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence: float = 0.4,
        device: str = "auto",
        object_class_names: Optional[List[str]] = None,
        desk_polygon_bottom_ratio: float = 0.55,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device not in _ALLOWED_DEVICES:
            device = "cpu"
        self.device = device
        self.confidence = max(0.01, min(1.0, float(confidence)))
        self.model = YOLO(validate_model_name(model_name))
        self.object_class_names = set(object_class_names or ["cell phone", "book", "laptop"])
        self.desk_polygon_bottom_ratio = desk_polygon_bottom_ratio
        self._names: Dict[int, str] = self.model.names  # type: ignore[assignment]

    def detect_raw(self, frame: np.ndarray) -> Tuple[List[Detection], List[Detection]]:
        """Return (person_detections, object_detections) without workspace assignment."""
        results = self.model.predict(frame, verbose=False, conf=self.confidence, device=self.device)
        result = results[0]

        persons: List[Detection] = []
        objects: List[Detection] = []

        if result.boxes is None:
            return [], []

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for bbox, conf, cls_id in zip(boxes, confs, cls_ids):
            name = self._names.get(cls_id, str(cls_id))
            det = Detection(
                bbox=bbox.astype(np.float32),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=name,
            )
            if cls_id == COCO_PERSON:
                persons.append(det)
            elif name in self.object_class_names or cls_id in OBJECT_CLASS_MAP:
                objects.append(det)

        return persons, objects

    def detect(self, frame: np.ndarray) -> Tuple[List[WorkspaceROI], List[Detection]]:
        h, w = frame.shape[:2]
        persons, objects = self.detect_raw(frame)

        workspaces: List[WorkspaceROI] = []
        for i, person in enumerate(persons):
            poly = _desk_polygon_from_person(
                person.bbox, h, w, bottom_ratio=self.desk_polygon_bottom_ratio
            )
            workspaces.append(
                WorkspaceROI(
                    person_id=i,
                    polygon=poly,
                    bbox=person.bbox,
                    confidence=person.confidence,
                )
            )

        return workspaces, objects
