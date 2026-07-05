"""Input validation for CLI sources and configuration paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union
from urllib.parse import urlparse

SourceType = Union[int, str, Path]

_ALLOWED_STREAM_SCHEMES = frozenset({"rtsp", "rtmp", "http", "https"})
_MAX_FRAMES_LIMIT = 10_000_000


def sanitize_camera_id(camera_id: str, max_len: int = 64) -> str:
    cleaned = "".join(c for c in camera_id if c.isalnum() or c in "-_")
    return (cleaned or "default")[:max_len]


def validate_max_frames(max_frames: Optional[int]) -> Optional[int]:
    if max_frames is None:
        return None
    if max_frames < 1:
        raise ValueError(f"--max-frames must be >= 1, got {max_frames}")
    if max_frames > _MAX_FRAMES_LIMIT:
        raise ValueError(f"--max-frames exceeds limit ({_MAX_FRAMES_LIMIT})")
    return max_frames


def validate_output_dir(output_dir: Optional[Path]) -> Optional[Path]:
    if output_dir is None:
        return None
    resolved = output_dir.expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"Output path is not a directory: {output_dir}")
    return resolved


def validate_backend_url(url: str) -> str:
    """Allow only http(s)/ws(s) backend URLs."""
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in ("http", "https", "ws", "wss"):
        raise ValueError(f"Backend URL must use http(s) or ws(s): {url}")
    if not parsed.netloc:
        raise ValueError(f"Backend URL missing host: {url}")
    return str(url).strip()


def validate_model_path(model_path: Optional[Path]) -> Optional[Path]:
    """Reject path traversal in model checkpoint paths."""
    if model_path is None:
        return None
    if ".." in model_path.parts:
        raise ValueError(f"Model path must not contain '..': {model_path}")
    return model_path.expanduser().resolve()


def validate_model_name(model_name: str) -> str:
    """Reject path traversal in YOLO model paths."""
    name = str(model_name).strip()
    if not name:
        raise ValueError("Model name cannot be empty")
    if ".." in Path(name).parts:
        raise ValueError(f"Model path must not contain '..': {model_name}")
    return name


def validate_config_path(config_path: Optional[Path]) -> Optional[Path]:
    if config_path is None:
        return None
    resolved = config_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not resolved.is_file():
        raise ValueError(f"Config path is not a file: {config_path}")
    return resolved


def validate_config_values(config: Dict[str, Any]) -> Dict[str, Any]:
    """Clamp obviously invalid numeric config values to safe defaults."""
    rules = config.setdefault("rules", {})
    for key, default, lo, hi in (
        ("head_yaw_threshold_deg", 35.0, 1.0, 180.0),
        ("head_yaw_window_sec", 3.0, 0.1, 60.0),
        ("head_yaw_integrated_threshold", 90.0, 1.0, 10_000.0),
        ("head_yaw_baseline_alpha", 0.02, 0.001, 1.0),
        ("hand_proximity_margin_px", 60.0, 0.0, 500.0),
        ("alert_cooldown_sec", 2.0, 0.0, 300.0),
        ("object_confidence_min", 0.5, 0.0, 1.0),
        ("desk_polygon_bottom_ratio", 0.55, 0.1, 0.95),
    ):
        val = rules.get(key, default)
        if not isinstance(val, (int, float)) or not (lo <= float(val) <= hi):
            rules[key] = default
        else:
            rules[key] = float(val)

    smooth = rules.get("temporal_smoothing_frames", 5)
    if not isinstance(smooth, int) or not (1 <= smooth <= 120):
        rules["temporal_smoothing_frames"] = 5

    tel = config.setdefault("telemetry", {})
    for key, default, lo, hi in (
        ("max_payload_bytes", 1024, 64, 65_536),
        ("max_events", 10_000, 1, 1_000_000),
        ("window_sec", 3.0, 0.1, 60.0),
    ):
        val = tel.get(key, default)
        if not isinstance(val, (int, float)) or not (lo <= float(val) <= hi):
            tel[key] = default

    stgcn = config.setdefault("stgcn", {})
    seq = stgcn.get("sequence_frames", 90)
    if not isinstance(seq, int) or not (1 <= seq <= 600):
        stgcn["sequence_frames"] = 90
    persons = stgcn.get("max_persons", 32)
    if not isinstance(persons, int) or not (1 <= persons <= 256):
        stgcn["max_persons"] = 32
    cheat_thr = stgcn.get("cheat_threshold", 0.65)
    if not isinstance(cheat_thr, (int, float)) or not (0.0 < float(cheat_thr) <= 1.0):
        stgcn["cheat_threshold"] = 0.65

    track = config.setdefault("tracking", {})
    iou = track.get("iou_threshold", 0.5)
    if not isinstance(iou, (int, float)) or not (0.0 < float(iou) <= 1.0):
        track["iou_threshold"] = 0.5
    max_age = track.get("max_age", 30)
    if not isinstance(max_age, int) or not (1 <= max_age <= 300):
        track["max_age"] = 30

    cap = config.setdefault("capture", {})
    fps_limit = cap.get("fps_limit", 30)
    if not isinstance(fps_limit, (int, float)) or not (0 < float(fps_limit) <= 120):
        cap["fps_limit"] = 30

    det = config.setdefault("detection", {})
    conf = det.get("confidence", 0.4)
    if not isinstance(conf, (int, float)) or not (0.0 < float(conf) <= 1.0):
        det["confidence"] = 0.4
    device = str(det.get("device", "auto")).lower()
    if device not in {"auto", "cpu", "cuda", "mps"}:
        det["device"] = "auto"

    return config


def sanitize_log_source(source: SourceType) -> str:
    """Redact credentials from RTSP/HTTP URLs for safe logging."""
    text = str(source)
    parsed = urlparse(text)
    if parsed.scheme in _ALLOWED_STREAM_SCHEMES and parsed.netloc and "@" in parsed.netloc:
        host = parsed.netloc.split("@", 1)[-1]
        return f"{parsed.scheme}://***@{host}{parsed.path or ''}"
    return text


def validate_source(source: SourceType) -> SourceType:
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Webcam index must be non-negative: {source}")
        return source

    text = str(source).strip()
    if not text:
        raise ValueError("Video source cannot be empty")

    if text.isdigit():
        return int(text)
    if text.lstrip("-").isdigit():
        idx = int(text)
        if idx < 0:
            raise ValueError(f"Webcam index must be non-negative: {source}")
        return idx

    parsed = urlparse(text)
    if parsed.scheme in _ALLOWED_STREAM_SCHEMES and parsed.netloc:
        return text

    path = Path(text).expanduser()
    if ".." in path.parts:
        raise ValueError(f"Source path must not contain '..': {source}")
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Video source not found: {source}")
    if not resolved.is_file():
        raise ValueError(f"Video source is not a file: {source}")
    return str(resolved)
