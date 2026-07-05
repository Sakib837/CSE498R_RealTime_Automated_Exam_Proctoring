"""Tests for IoU person tracker."""

import numpy as np

from baseline.tracking.iou_tracker import IoUTracker, box_iou


def test_box_iou_identical():
    a = np.array([0, 0, 10, 10], dtype=np.float32)
    assert box_iou(a, a) == 1.0


def test_box_iou_disjoint():
    a = np.array([0, 0, 10, 10], dtype=np.float32)
    b = np.array([20, 20, 30, 30], dtype=np.float32)
    assert box_iou(a, b) == 0.0


def test_tracker_assigns_persistent_ids():
    tracker = IoUTracker(iou_threshold=0.3, max_age=5)
    det1 = (np.array([10, 10, 50, 50], dtype=np.float32), 0.9)
    tracks = tracker.update([det1])
    assert len(tracks) == 1
    tid = tracks[0].track_id

    det2 = (np.array([12, 12, 52, 52], dtype=np.float32), 0.9)
    tracks2 = tracker.update([det2])
    assert tracks2[0].track_id == tid


def test_tracker_new_detection_new_id():
    tracker = IoUTracker(iou_threshold=0.5)
    t1 = tracker.update([(np.array([0, 0, 10, 10], dtype=np.float32), 0.9)])
    t2 = tracker.update([(np.array([100, 100, 110, 110], dtype=np.float32), 0.9)])
    assert t2[0].track_id != t1[0].track_id
