"""Security and validation tests (iteration 5)."""

import pytest
from pathlib import Path

from baseline.telemetry.remote_client import TelemetryRemoteClient
from baseline.validation import validate_backend_url, validate_model_path, validate_model_name


def test_validate_backend_url_rejects_file_scheme():
    with pytest.raises(ValueError):
        validate_backend_url("file:///etc/passwd")


def test_validate_model_path_rejects_traversal():
    with pytest.raises(ValueError):
        validate_model_path(Path("../../../etc/passwd"))


def test_validate_model_name_rejects_traversal():
    with pytest.raises(ValueError):
        validate_model_name("../../secret.pt")


def test_remote_client_rejects_invalid_url():
    with pytest.raises(ValueError):
        TelemetryRemoteClient("javascript:alert(1)")
