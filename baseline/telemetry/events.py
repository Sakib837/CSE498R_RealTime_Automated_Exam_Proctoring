"""Compact telemetry serialization for baseline alerts (<1 KB per event)."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional

from baseline.rules.anomaly_engine import RuleAlert


@dataclass
class AlertEvent:
    """Compact alert payload emitted by the baseline pipeline."""

    alert_type: str
    person_id: int
    confidence: float
    timestamp_sec: float
    camera_id: str = "default"
    window_sec: float = 3.0
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "t": self.alert_type,
            "p": self.person_id,
            "c": self.confidence,
            "ts": round(self.timestamp_sec, 3),
            "cam": self.camera_id,
            "w": self.window_sec,
            "d": self.details,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @property
    def payload_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))

    @classmethod
    def from_rule_alert(
        cls,
        alert: RuleAlert,
        camera_id: str = "default",
        window_sec: float = 3.0,
    ) -> "AlertEvent":
        return cls(
            alert_type=alert.alert_type,
            person_id=alert.person_id,
            confidence=alert.confidence,
            timestamp_sec=alert.timestamp_sec,
            camera_id=camera_id,
            window_sec=window_sec,
            details=dict(alert.details),
        )


@dataclass
class TelemetryStats:
    frames_processed: int = 0
    alerts_emitted: int = 0
    alerts_dropped: int = 0
    avg_latency_ms: float = 0.0
    avg_fps: float = 0.0
    max_payload_bytes: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


class TelemetryEmitter:
    """Serialize and optionally persist compact alert events."""

    def __init__(
        self,
        camera_id: str = "default",
        window_sec: float = 3.0,
        max_payload_bytes: int = 1024,
        max_events: int = 10_000,
    ) -> None:
        self.camera_id = camera_id
        self.window_sec = window_sec
        self.max_payload_bytes = max_payload_bytes
        self.max_events = max_events
        self.events: Deque[AlertEvent] = deque(maxlen=max_events if max_events > 0 else 1)
        self._latencies: Deque[float] = deque(maxlen=10_000)
        self._alerts_dropped = 0

    def record_latency(self, latency_sec: float) -> None:
        self._latencies.append(latency_sec)

    def _fit_payload(self, event: AlertEvent) -> AlertEvent:
        """Shrink event details until serialized payload is under the byte limit."""
        if event.payload_bytes <= self.max_payload_bytes:
            return event
        event.details = {"truncated": True}
        if event.payload_bytes <= self.max_payload_bytes:
            return event
        event.details = {}
        if event.payload_bytes > self.max_payload_bytes:
            event.confidence = round(event.confidence, 2)
        return event

    def emit(self, alert: RuleAlert) -> Optional[AlertEvent]:
        if self.max_events <= 0:
            self._alerts_dropped += 1
            return None
        if len(self.events) >= self.max_events:
            self._alerts_dropped += 1
            return None

        event = AlertEvent.from_rule_alert(
            alert,
            camera_id=self.camera_id,
            window_sec=self.window_sec,
        )
        event = self._fit_payload(event)
        self.events.append(event)
        return event

    def stats(self, frames_processed: int, elapsed_sec: float = 0.0) -> TelemetryStats:
        avg_s = sum(self._latencies) / len(self._latencies) if self._latencies else 0.0
        max_payload = max((e.payload_bytes for e in self.events), default=0)
        return TelemetryStats(
            frames_processed=frames_processed,
            alerts_emitted=len(self.events),
            alerts_dropped=self._alerts_dropped,
            avg_latency_ms=round(avg_s * 1000, 1),
            avg_fps=round(frames_processed / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
            max_payload_bytes=max_payload,
        )

    def export_jsonl(self, path: str) -> None:
        out = Path(path)
        if ".." in out.parts:
            raise ValueError(f"Export path must not contain '..': {path}")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for event in self.events:
                f.write(event.to_json() + "\n")
        tmp.replace(out)
