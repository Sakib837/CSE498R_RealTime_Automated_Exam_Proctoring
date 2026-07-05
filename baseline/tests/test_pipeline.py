"""Tests for pipeline frame validation."""

import numpy as np
import pytest

from baseline.pipeline import BaselinePipeline


_MINIMAL_CONFIG = {
    "stgcn": {"enabled": False},
    "snapshots": {"enabled": False},
    "telemetry": {},
    "tracking": {"enabled": False},
}


def test_process_frame_rejects_invalid_frame():
    pipeline = BaselinePipeline(config=_MINIMAL_CONFIG)
    with pytest.raises(ValueError, match="BGR image"):
        pipeline.process_frame(None)
    with pytest.raises(ValueError, match="BGR image"):
        pipeline.process_frame(np.zeros((10, 10), dtype=np.uint8))
