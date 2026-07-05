"""Tests for camera ID sanitization and FPS stats."""

from baseline.telemetry.events import TelemetryEmitter
from baseline.validation import sanitize_camera_id


def test_sanitize_camera_id_strips_unsafe_chars():
    assert sanitize_camera_id("cam-01_room") == "cam-01_room"
    assert sanitize_camera_id("user@email.com") == "useremailcom"


def test_avg_fps_calculation():
    emitter = TelemetryEmitter()
    for _ in range(30):
        emitter.record_latency(0.033)
    stats = emitter.stats(frames_processed=30, elapsed_sec=1.0)
    assert stats.avg_fps == 30.0
    assert stats.avg_latency_ms == 33.0
