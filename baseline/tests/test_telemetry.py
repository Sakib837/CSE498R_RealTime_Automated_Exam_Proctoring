"""Tests for telemetry payload limits and event bounds."""

from baseline.rules.anomaly_engine import RuleAlert
from baseline.telemetry.events import TelemetryEmitter


def test_payload_truncation_under_limit():
    emitter = TelemetryEmitter(max_payload_bytes=200)
    huge_details = {"blob": "x" * 5000}
    alert = RuleAlert(
        alert_type="OBJECT_DETECTED",
        person_id=0,
        confidence=0.9,
        timestamp_sec=1.0,
        details=huge_details,
    )
    event = emitter.emit(alert)
    assert event is not None
    assert event.payload_bytes <= 200


def test_max_events_zero_drops_all():
    emitter = TelemetryEmitter(max_events=0, max_payload_bytes=1024)
    event = emitter.emit(
        RuleAlert("HEAD_YAW", 0, 0.5, 1.0, details={})
    )
    assert event is None
    assert len(emitter.events) == 0
    stats = emitter.stats(frames_processed=1, elapsed_sec=1.0)
    assert stats.alerts_dropped == 1


def test_export_jsonl_atomic(tmp_path):
    emitter = TelemetryEmitter(max_payload_bytes=1024)
    emitter.emit(RuleAlert("HEAD_YAW", 0, 0.5, 1.0, details={"x": 1}))
    out = tmp_path / "alerts.jsonl"
    emitter.export_jsonl(str(out))
    assert out.exists()
    assert out.read_text(encoding="utf-8").strip().startswith("{")


def test_max_events_cap():
    emitter = TelemetryEmitter(max_events=2, max_payload_bytes=1024)
    for i in range(4):
        emitter.emit(
            RuleAlert("HEAD_YAW", 0, 0.5, float(i), details={"i": i})
        )
    assert len(emitter.events) == 2
    stats = emitter.stats(frames_processed=4, elapsed_sec=1.0)
    assert stats.alerts_dropped == 2
