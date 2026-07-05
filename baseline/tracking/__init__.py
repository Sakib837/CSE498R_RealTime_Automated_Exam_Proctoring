"""Multi-person tracking for baseline pipeline (Phase C)."""

from baseline.tracking.iou_tracker import IoUTracker, PersonTrack, box_iou

__all__ = ["IoUTracker", "PersonTrack", "box_iou"]
