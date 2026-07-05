"""Temporal smoothing buffers for rule-based alerts."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Generic, Hashable, Optional, TypeVar

T = TypeVar("T")


class TemporalSmoother(Generic[T]):
    """
    Require N consecutive positive frames before emitting an alert.

    Also supports sliding-window aggregation for scalar signals.
    """

    def __init__(self, window_frames: int = 5, max_keys: int = 512) -> None:
        self.window_frames = window_frames
        self.max_keys = max_keys
        self._buffers: Dict[Hashable, Deque[bool]] = {}

    def update(self, key: Hashable, positive: bool) -> bool:
        if key not in self._buffers and len(self._buffers) >= self.max_keys:
            self._buffers.pop(next(iter(self._buffers)))
        buf = self._buffers.setdefault(key, deque(maxlen=self.window_frames))
        buf.append(positive)
        if len(buf) < self.window_frames:
            return False
        return all(buf)

    def reset(self, key: Hashable) -> None:
        self._buffers.pop(key, None)


class ScalarWindow:
    """Fixed-length window for integrated scalar metrics (e.g. yaw deviation)."""

    def __init__(self, maxlen: int) -> None:
        self.maxlen = maxlen
        self._values: Deque[float] = deque(maxlen=maxlen)

    def append(self, value: float) -> None:
        self._values.append(value)

    def integrated_abs(self) -> float:
        return sum(abs(v) for v in self._values)

    def mean(self) -> float:
        if not self._values:
            return 0.0
        return sum(self._values) / len(self._values)

    def __len__(self) -> int:
        return len(self._values)
