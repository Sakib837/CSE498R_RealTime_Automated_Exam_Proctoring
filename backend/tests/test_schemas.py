"""Tests for backend schema validation."""

import pytest
from pydantic import ValidationError

from backend.app.schemas import AlertIn


def test_alert_in_valid():
    a = AlertIn.model_validate({
        "t": "HEAD_YAW", "p": 1, "c": 0.8, "ts": 12.5, "cam": "cam01", "d": {},
    })
    assert a.t == "HEAD_YAW"


def test_alert_in_rejects_unknown_type():
    with pytest.raises(ValidationError):
        AlertIn.model_validate({
            "t": "INVALID", "p": 1, "c": 0.8, "ts": 1.0,
        })


def test_alert_in_truncates_large_details():
    a = AlertIn.model_validate({
        "t": "OBJECT_DETECTED", "p": 0, "c": 0.9, "ts": 1.0,
        "d": {"x": "y" * 1000},
    })
    assert "truncated" in a.d
