"""Tests for rule-based anomaly engine semantics."""

import numpy as np

from baseline.detection.yolo_detector import WorkspaceROI
from baseline.pose.head_pose import HeadPose
from baseline.pose.pose_estimator import LEFT_WRIST, PoseEstimate
from baseline.rules.anomaly_engine import AnomalyEngine


def _pose(person_id: int, yaw: float, wrist_xy: tuple[float, float]) -> PoseEstimate:
    landmarks = np.zeros((33, 3), dtype=np.float32)
    landmarks[LEFT_WRIST] = [0.5, 0.5, 1.0]
    pixels = np.zeros((33, 2), dtype=np.float32)
    pixels[LEFT_WRIST] = wrist_xy
    return PoseEstimate(
        person_id=person_id,
        landmarks=landmarks,
        image_landmarks=pixels,
        head_pose=HeadPose(yaw_deg=yaw, pitch_deg=0.0, roll_deg=0.0, confidence=1.0),
        bbox=np.array([0, 0, 10, 10], dtype=np.float32),
    )


def test_yaw_uses_per_person_baseline():
    engine = AnomalyEngine(
        head_yaw_threshold_deg=10.0,
        head_yaw_integrated_threshold=1000.0,
        temporal_smoothing_frames=1,
        alert_cooldown_sec=0.0,
        head_yaw_baseline_alpha=0.5,
    )
    # First frame establishes baseline near 0°
    engine.evaluate(0.0, (480, 640), [], [], [_pose(0, 0.0, (10, 10))])
    # Large deviation from calibrated baseline should trigger
    alerts = engine.evaluate(
        0.1,
        (480, 640),
        [],
        [],
        [_pose(0, 40.0, (10, 10))],
    )
    assert any(a.alert_type == "HEAD_YAW" for a in alerts)
    head = next(a for a in alerts if a.alert_type == "HEAD_YAW")
    assert "theta_base_deg" in head.details
    assert head.details["abs_dev_deg"] >= 10.0


def test_hand_proximity_cross_desk_breach():
    engine = AnomalyEngine(
        temporal_smoothing_frames=1,
        alert_cooldown_sec=0.0,
        hand_proximity_margin_px=5.0,
    )
    desk0 = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    desk1 = np.array([[200, 0], [300, 0], [300, 100], [200, 100]], dtype=np.float32)
    workspaces = [
        WorkspaceROI(0, desk0, np.array([0, 0, 100, 100]), 1.0),
        WorkspaceROI(1, desk1, np.array([200, 0, 300, 100]), 1.0),
    ]
    # Person 0's left wrist inside person 1's desk
    pose0 = _pose(0, 0.0, (250.0, 50.0))
    alerts = engine.evaluate(1.0, (480, 640), workspaces, [], [pose0])
    assert any(a.alert_type == "HAND_PROXIMITY" for a in alerts)
    hp = next(a for a in alerts if a.alert_type == "HAND_PROXIMITY")
    assert hp.details["breached_desk_id"] == 1


def test_hand_proximity_ignores_own_desk():
    engine = AnomalyEngine(
        temporal_smoothing_frames=1,
        alert_cooldown_sec=0.0,
    )
    desk0 = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    workspaces = [WorkspaceROI(0, desk0, np.array([0, 0, 100, 100]), 1.0)]
    pose0 = _pose(0, 0.0, (50.0, 50.0))
    alerts = engine.evaluate(1.0, (480, 640), workspaces, [], [pose0])
    assert not any(a.alert_type == "HAND_PROXIMITY" for a in alerts)
