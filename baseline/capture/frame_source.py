"""RTSP/USB/file frame capture via OpenCV."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import cv2
import numpy as np


SourceType = Union[int, str, Path]


class FrameSource:
    """OpenCV-backed video source for webcam, RTSP, or file paths."""

    def __init__(
        self,
        source: SourceType = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps_limit: Optional[float] = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps_limit = fps_limit
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_idx = 0
        self._last_frame_time = 0.0

    def open(self) -> None:
        src = self.source
        if isinstance(src, Path):
            src = str(src)
        elif isinstance(src, str) and src.isdigit():
            src = int(src)

        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

        if self.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self._frame_idx = 0
        self._last_frame_time = 0.0

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 30.0

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Return (ok, frame_bgr, timestamp_sec)."""
        if self._cap is None:
            raise RuntimeError("FrameSource not opened")
        ok, frame = self._cap.read()
        ts = time.perf_counter()
        if ok:
            self._frame_idx += 1
        return ok, frame if ok else None, ts

    def frames(self, max_frames: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray, float]]:
        """Yield (frame_index, frame_bgr, timestamp_sec)."""
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                break
            ok, frame, ts = self.read()
            if not ok or frame is None:
                break
            if self.fps_limit and self.fps_limit > 0:
                min_interval = 1.0 / self.fps_limit
                elapsed = ts - self._last_frame_time
                if self._last_frame_time > 0 and elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                    ts = time.perf_counter()
            self._last_frame_time = ts
            yield self._frame_idx - 1, frame, ts
            count += 1
