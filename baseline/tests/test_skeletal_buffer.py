"""Tests for ST-GCN skeletal sequence buffer."""

import numpy as np

from baseline.pose.head_pose import HeadPose
from baseline.pose.pose_estimator import PoseEstimate
from baseline.rules.skeletal_buffer import SkeletalSequenceBuffer


def _pose(pid: int, x: float) -> PoseEstimate:
    landmarks = np.full((33, 3), x, dtype=np.float32)
    return PoseEstimate(
        person_id=pid,
        landmarks=landmarks,
        image_landmarks=np.zeros((33, 2), dtype=np.float32),
        head_pose=HeadPose(0.0, 0.0, 0.0, 1.0),
        bbox=np.zeros(4, dtype=np.float32),
    )


def test_skeletal_buffer_accumulates_sequence():
    buf = SkeletalSequenceBuffer(window_frames=5)
    for i in range(3):
        buf.update([_pose(0, float(i))])
    seq = buf.get_sequence(0)
    assert seq is not None
    assert seq.shape == (3, 33, 3)
    assert seq[-1, 0, 0] == 2.0


def test_skeletal_buffer_evicts_stale_persons():
    buf = SkeletalSequenceBuffer(window_frames=5, max_persons=2)
    buf.update([_pose(0, 1.0)])
    buf.update([_pose(1, 2.0)])
    buf.update([_pose(2, 3.0)])
    assert 2 in buf.person_ids()
    assert 0 not in buf.person_ids()


def test_skeletal_buffer_unknown_person_returns_none():
    buf = SkeletalSequenceBuffer(window_frames=5)
    assert buf.get_sequence(99) is None
