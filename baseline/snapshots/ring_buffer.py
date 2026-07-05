"""Ring buffer of recent frames saved as JPEG on alert."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


class SnapshotRingBuffer:
    """Keep the last N seconds of frames; export a keyframe when an alert fires."""

    def __init__(
        self,
        buffer_sec: float = 4.0,
        fps: float = 30.0,
        output_dir: str | Path = "baseline/snapshots",
        jpeg_quality: int = 75,
    ) -> None:
        self.buffer_sec = max(1.0, min(buffer_sec, 10.0))
        self.fps = max(1.0, fps)
        self.maxlen = max(1, int(self.buffer_sec * self.fps))
        self.output_dir = Path(output_dir)
        self.jpeg_quality = max(50, min(jpeg_quality, 95))
        self._frames: Deque[Tuple[float, np.ndarray]] = deque(maxlen=self.maxlen)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def set_fps(self, fps: float) -> None:
        if fps > 0:
            self.fps = fps
            self.maxlen = max(1, int(self.buffer_sec * self.fps))
            self._frames = deque(self._frames, maxlen=self.maxlen)

    def push(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> None:
        ts = timestamp_sec if timestamp_sec is not None else time.time()
        self._frames.append((ts, frame.copy()))

    def save_alert_snapshot(
        self,
        alert_type: str,
        person_id: int,
        timestamp_sec: float,
    ) -> Optional[str]:
        """Save middle frame of buffer; return relative path for telemetry details."""
        if not self._frames:
            return None
        mid = self._frames[len(self._frames) // 2][1]
        safe_type = "".join(c for c in alert_type if c.isalnum() or c == "_")[:24]
        name = f"{safe_type}_p{person_id}_{int(timestamp_sec * 1000)}.jpg"
        out = self.output_dir / name
        if ".." in out.parts:
            return None
        ok = cv2.imwrite(
            str(out),
            mid,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return None
        return name
