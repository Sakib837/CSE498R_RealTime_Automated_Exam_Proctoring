"""End-to-end baseline proctoring pipeline orchestrator."""

from __future__ import annotations

import time
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

import numpy as np

from baseline.capture.frame_source import FrameSource
from baseline.validation import validate_config_path, validate_config_values
from baseline.detection.yolo_detector import YoloDetector
from baseline.pose.pose_estimator import PoseEstimator
from baseline.rules.anomaly_engine import AnomalyEngine, RuleAlert
from baseline.rules.skeletal_buffer import SkeletalSequenceBuffer
from baseline.telemetry.events import AlertEvent, TelemetryEmitter, TelemetryStats
from baseline.tracking.person_tracker import PersonTracker

SourceType = Union[int, str, Path]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    default = Path(__file__).resolve().parent / "config.yaml"
    path = validate_config_path(config_path) if config_path is not None else default
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    raw = data if isinstance(data, dict) else {}
    return validate_config_values(raw)


class ProctoringPipeline:
    """
    Full proctoring pipeline (Proposal v2.2):
    capture -> YOLO -> tracking -> multi-ROI pose -> rules + ST-GCN -> telemetry.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        camera_id: str = "default",
    ) -> None:
        self.config = validate_config_values(config) if config is not None else load_config()
        cap_cfg = self.config.get("capture", {})
        det_cfg = self.config.get("detection", {})
        pose_cfg = self.config.get("pose", {})
        rules_cfg = self.config.get("rules", {})
        tel_cfg = self.config.get("telemetry", {})
        stgcn_cfg = self.config.get("stgcn", {})
        track_cfg = self.config.get("tracking", {})

        self.detector = YoloDetector(
            model_name=det_cfg.get("model", "yolov8n.pt"),
            confidence=det_cfg.get("confidence", 0.4),
            device=det_cfg.get("device", "auto"),
            object_class_names=det_cfg.get("object_classes"),
            desk_polygon_bottom_ratio=rules_cfg.get("desk_polygon_bottom_ratio", 0.55),
        )
        self.pose_estimator = PoseEstimator(
            min_detection_confidence=pose_cfg.get("min_detection_confidence", 0.5),
            min_tracking_confidence=pose_cfg.get("min_tracking_confidence", 0.5),
            model_complexity=pose_cfg.get("model_complexity", 1),
        )
        self.anomaly_engine = AnomalyEngine(
            head_yaw_threshold_deg=rules_cfg.get("head_yaw_threshold_deg", 35.0),
            head_yaw_window_sec=rules_cfg.get("head_yaw_window_sec", 3.0),
            head_yaw_integrated_threshold=rules_cfg.get("head_yaw_integrated_threshold", 90.0),
            head_yaw_baseline_alpha=rules_cfg.get("head_yaw_baseline_alpha", 0.02),
            hand_proximity_margin_px=rules_cfg.get("hand_proximity_margin_px", 60.0),
            temporal_smoothing_frames=rules_cfg.get("temporal_smoothing_frames", 5),
            alert_cooldown_sec=rules_cfg.get("alert_cooldown_sec", 2.0),
            object_confidence_min=rules_cfg.get("object_confidence_min", 0.5),
            max_persons=stgcn_cfg.get("max_persons", 32),
        )
        self.telemetry = TelemetryEmitter(
            camera_id=camera_id,
            window_sec=tel_cfg.get("window_sec", 3.0),
            max_payload_bytes=tel_cfg.get("max_payload_bytes", 1024),
            max_events=tel_cfg.get("max_events", 10_000),
        )
        self._cap_cfg = cap_cfg
        self.skeletal_buffer = SkeletalSequenceBuffer(
            window_frames=stgcn_cfg.get("sequence_frames", 90),
            max_persons=stgcn_cfg.get("max_persons", 32),
        )

        self._tracking_enabled = track_cfg.get("enabled", True)
        self.person_tracker = PersonTracker(
            iou_threshold=track_cfg.get("iou_threshold", 0.5),
            max_age=track_cfg.get("max_age", 30),
            desk_polygon_bottom_ratio=rules_cfg.get("desk_polygon_bottom_ratio", 0.55),
        )

        self._stgcn_scorer = None
        if stgcn_cfg.get("enabled", False):
            from baseline.stgcn.scorer import STGCNScorer

            model_path = stgcn_cfg.get("model_path")
            self._stgcn_scorer = STGCNScorer(
                model_path=Path(model_path) if model_path else None,
                sequence_frames=stgcn_cfg.get("sequence_frames", 90),
                cheat_threshold=stgcn_cfg.get("cheat_threshold", 0.65),
                ablation_mode=stgcn_cfg.get("ablation_mode", "full"),
                device=stgcn_cfg.get("device", "auto"),
            )

        self._remote_client = None
        backend_url = tel_cfg.get("backend_url")
        if backend_url:
            from baseline.telemetry.remote_client import TelemetryRemoteClient
            import os

            api_key = tel_cfg.get("api_key") or os.getenv("PROCTOR_API_KEY")
            self._remote_client = TelemetryRemoteClient(
                backend_url=str(backend_url),
                api_key=api_key or None,
                max_queue=tel_cfg.get("remote_max_queue", 500),
            )

        snap_cfg = self.config.get("snapshots", {})
        self._snapshots_enabled = snap_cfg.get("enabled", False)
        self._snapshot_buffer = None
        if self._snapshots_enabled:
            from baseline.snapshots.ring_buffer import SnapshotRingBuffer

            repo_root = Path(__file__).resolve().parent.parent
            snap_env = os.getenv("SNAPSHOT_ROOT")
            if snap_env:
                out_dir = Path(snap_env).resolve()
            else:
                out_dir = Path(snap_cfg.get("output_dir", "baseline/snapshots"))
                if not out_dir.is_absolute():
                    out_dir = repo_root / out_dir
            self._snapshot_buffer = SnapshotRingBuffer(
                buffer_sec=snap_cfg.get("buffer_sec", 4.0),
                fps=cap_cfg.get("fps_limit", 30),
                output_dir=out_dir,
                jpeg_quality=snap_cfg.get("jpeg_quality", 75),
            )

        if stgcn_cfg.get("enabled", False) and self._stgcn_scorer is not None:
            if not getattr(self._stgcn_scorer, "_loaded", False):
                import warnings

                warnings.warn(
                    "ST-GCN enabled but checkpoint not loaded — only rule-based alerts will fire. "
                    f"Train or place weights at {stgcn_cfg.get('model_path')}",
                    stacklevel=2,
                )

    def close(self) -> None:
        self.pose_estimator.close()
        if self._remote_client is not None:
            self._remote_client.close()

    def process_frame(self, frame, timestamp_sec: Optional[float] = None) -> List[AlertEvent]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must be a BGR image ndarray with shape (H, W, 3)")
        t0 = time.perf_counter()
        ts = timestamp_sec if timestamp_sec is not None else t0

        if self._snapshot_buffer is not None:
            self._snapshot_buffer.push(frame, timestamp_sec=ts)

        if self._tracking_enabled:
            persons, objects = self.detector.detect_raw(frame)
            _, workspaces = self.person_tracker.update(persons, frame.shape[:2])
        else:
            workspaces, objects = self.detector.detect(frame)

        poses = self.pose_estimator.estimate(frame, workspaces)
        self.skeletal_buffer.update(poses)

        rule_alerts = self.anomaly_engine.evaluate(
            timestamp_sec=ts,
            frame_shape=frame.shape[:2],
            workspaces=workspaces,
            objects=objects,
            poses=poses,
        )

        if self._stgcn_scorer is not None:
            self._stgcn_scorer.update_modalities(poses, objects, workspaces)
            rule_alerts.extend(
                self._stgcn_scorer.score(self.skeletal_buffer, timestamp_sec=ts)
            )

        events: List[AlertEvent] = []
        for alert in rule_alerts:
            if self._snapshot_buffer is not None:
                snap_path = self._snapshot_buffer.save_alert_snapshot(
                    alert.alert_type, alert.person_id, ts
                )
                if snap_path:
                    alert.details["snapshot"] = snap_path
            event = self.telemetry.emit(alert)
            if event:
                events.append(event)
                if self._remote_client is not None:
                    self._remote_client.send(event)

        self.telemetry.record_latency(time.perf_counter() - t0)
        return events

    def run(
        self,
        source: SourceType,
        max_frames: Optional[int] = None,
        display: bool = False,
    ) -> TelemetryStats:
        width = self._cap_cfg.get("width")
        height = self._cap_cfg.get("height")
        fps_limit = self._cap_cfg.get("fps_limit")

        frames_done = 0
        t_start = time.perf_counter()
        with FrameSource(source, width=width, height=height, fps_limit=fps_limit) as cap:
            self.anomaly_engine.set_fps(cap.fps)
            if self._snapshot_buffer is not None:
                self._snapshot_buffer.set_fps(cap.fps)
            for frame_idx, frame, ts in cap.frames(max_frames=max_frames):
                try:
                    events = self.process_frame(frame, timestamp_sec=ts)
                except ValueError:
                    continue
                frames_done += 1

                if display:
                    self._draw_overlay(frame, events)
                    import cv2

                    cv2.imshow("CSE498R Proctoring", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        if display:
            import cv2

            cv2.destroyAllWindows()

        elapsed = time.perf_counter() - t_start
        return self.telemetry.stats(frames_done, elapsed_sec=elapsed)

    def _draw_overlay(self, frame, events: List[AlertEvent]) -> None:
        import cv2

        for i, event in enumerate(events):
            label = f"{event.alert_type} p{event.person_id} {event.confidence:.2f}"
            cv2.putText(
                frame,
                label,
                (10, 30 + 25 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )


# Backward-compatible alias
BaselinePipeline = ProctoringPipeline
