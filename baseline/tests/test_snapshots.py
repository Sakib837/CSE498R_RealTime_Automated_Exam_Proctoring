"""Tests for snapshot ring buffer."""

import numpy as np

from baseline.snapshots.ring_buffer import SnapshotRingBuffer


def test_save_alert_snapshot_returns_filename(tmp_path):
    buf = SnapshotRingBuffer(buffer_sec=1.0, fps=10, output_dir=tmp_path)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    buf.push(frame, timestamp_sec=1.0)
    path = buf.save_alert_snapshot("HEAD_YAW", person_id=2, timestamp_sec=1.5)
    assert path is not None
    assert path.endswith(".jpg")
    assert (tmp_path / path.split("/")[-1]).exists() or list(tmp_path.glob("*.jpg"))
