"""Tests for input validation."""

from pathlib import Path

import pytest

from baseline.validation import validate_config_path, validate_source, validate_max_frames, validate_config_values, validate_model_name


def test_validate_source_rejects_negative_webcam_string():
    with pytest.raises(ValueError, match="non-negative"):
        validate_source("-1")
    assert validate_source("0") == 0
    assert validate_source(1) == 1


def test_validate_source_missing_file(tmp_path: Path):
    missing = tmp_path / "nope.mp4"
    with pytest.raises(FileNotFoundError):
        validate_source(str(missing))


def test_validate_source_rejects_traversal(tmp_path: Path):
    with pytest.raises(ValueError, match="\\.\\."):
        validate_source(str(tmp_path / ".." / "etc" / "passwd"))


def test_validate_config_path_missing():
    with pytest.raises(FileNotFoundError):
        validate_config_path(Path("/nonexistent/config.yaml"))


def test_validate_max_frames_rejects_non_positive():
    with pytest.raises(ValueError, match=">= 1"):
        validate_max_frames(0)
    with pytest.raises(ValueError, match=">= 1"):
        validate_max_frames(-5)


def test_validate_config_values_clamps_invalid_rules():
    cfg = validate_config_values({"rules": {"head_yaw_threshold_deg": -10, "temporal_smoothing_frames": 999}})
    assert cfg["rules"]["head_yaw_threshold_deg"] == 35.0
    assert cfg["rules"]["temporal_smoothing_frames"] == 5


def test_validate_model_name_rejects_traversal():
    with pytest.raises(ValueError, match="\\.\\."):
        validate_model_name("../../etc/passwd")


def test_sanitize_log_source_redacts_rtsp_credentials():
    from baseline.validation import sanitize_log_source

    redacted = sanitize_log_source("rtsp://user:secret@192.168.1.10/stream")
    assert "secret" not in redacted
    assert "user" not in redacted
    assert "192.168.1.10" in redacted
