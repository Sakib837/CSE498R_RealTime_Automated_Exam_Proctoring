"""Tests for temporal smoothing buffers."""

from baseline.rules.temporal import ScalarWindow, TemporalSmoother


def test_temporal_smoother_requires_consecutive_frames():
    smoother = TemporalSmoother[bool](window_frames=3)
    assert not smoother.update("k", True)
    assert not smoother.update("k", True)
    assert smoother.update("k", True)
    assert not smoother.update("k", False)


def test_scalar_window_integrated_abs():
    win = ScalarWindow(maxlen=3)
    win.append(10.0)
    win.append(-5.0)
    win.append(3.0)
    assert win.integrated_abs() == 18.0
