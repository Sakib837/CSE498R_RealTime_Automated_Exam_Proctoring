"""Rule-based anomaly engine: head yaw, hand proximity, object detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from baseline.detection.yolo_detector import Detection, OBJECT_CLASS_MAP, WorkspaceROI
from baseline.pose.pose_estimator import LEFT_WRIST, RIGHT_WRIST, PoseEstimate
from baseline.rules.geometry import point_in_polygon, point_near_polygon
from baseline.rules.temporal import ScalarWindow, TemporalSmoother

AlertType = str  # HEAD_YAW | HAND_PROXIMITY | OBJECT_DETECTED


@dataclass
class RuleAlert:
    alert_type: AlertType
    person_id: int
    confidence: float
    timestamp_sec: float
    details: Dict = field(default_factory=dict)


class AnomalyEngine:
    """Proposal v2.1 Phase 3 rule-based heuristics with temporal smoothing."""

    def __init__(
        self,
        head_yaw_threshold_deg: float = 35.0,
        head_yaw_window_sec: float = 3.0,
        head_yaw_integrated_threshold: float = 90.0,
        head_yaw_baseline_alpha: float = 0.02,
        hand_proximity_margin_px: float = 60.0,
        temporal_smoothing_frames: int = 5,
        alert_cooldown_sec: float = 2.0,
        object_confidence_min: float = 0.5,
        fps: float = 30.0,
        max_persons: int = 32,
    ) -> None:
        self.head_yaw_threshold_deg = head_yaw_threshold_deg
        self.head_yaw_window_sec = head_yaw_window_sec
        self.head_yaw_integrated_threshold = head_yaw_integrated_threshold
        self.head_yaw_baseline_alpha = head_yaw_baseline_alpha
        self.hand_proximity_margin_px = hand_proximity_margin_px
        self.object_confidence_min = object_confidence_min
        self.alert_cooldown_sec = alert_cooldown_sec
        self.fps = fps
        self.max_persons = max_persons

        window_frames = max(1, int(head_yaw_window_sec * fps))
        self._yaw_windows: Dict[int, ScalarWindow] = {}
        self._yaw_baseline: Dict[int, float] = {}
        self._yaw_window_len = window_frames
        self._smoother = TemporalSmoother[bool](temporal_smoothing_frames)
        self._last_alert: Dict[Tuple, float] = {}
        self._max_cooldown_keys = max_persons * 8

    def set_fps(self, fps: float) -> None:
        if fps > 0:
            self.fps = fps
            self._yaw_window_len = max(1, int(self.head_yaw_window_sec * fps))

    def evaluate(
        self,
        timestamp_sec: float,
        frame_shape: Tuple[int, int],
        workspaces: List[WorkspaceROI],
        objects: List[Detection],
        poses: List[PoseEstimate],
    ) -> List[RuleAlert]:
        alerts: List[RuleAlert] = []

        all_workspaces = workspaces if workspaces else []
        active_ids = {p.person_id for p in poses}
        self._prune_person_state(active_ids)

        for pose in poses:
            pid = pose.person_id

            # --- HEAD_YAW: per-person θ_base calibration + integrated |yaw - θ_base| ---
            if pose.head_pose is not None:
                yaw = pose.head_pose.yaw_deg
                theta_base = self._update_yaw_baseline(pid, yaw)
                abs_dev = abs(yaw - theta_base)

                if pid not in self._yaw_windows or self._yaw_windows[pid].maxlen != self._yaw_window_len:
                    self._yaw_windows[pid] = ScalarWindow(self._yaw_window_len)
                self._yaw_windows[pid].append(abs_dev)
                win = self._yaw_windows[pid]

                instant = abs_dev >= self.head_yaw_threshold_deg
                integrated = win.integrated_abs()
                window_trigger = integrated >= self.head_yaw_integrated_threshold
                positive = instant or window_trigger

                if self._smoother.update(f"HEAD_YAW:{pid}", positive):
                    conf = min(1.0, integrated / max(self.head_yaw_integrated_threshold, 1.0))
                    conf *= pose.head_pose.confidence
                    alert = self._maybe_emit(
                        "HEAD_YAW",
                        pid,
                        timestamp_sec,
                        conf,
                        {
                            "yaw_deg": round(yaw, 1),
                            "theta_base_deg": round(theta_base, 1),
                            "abs_dev_deg": round(abs_dev, 1),
                            "integrated_abs_dev": round(integrated, 1),
                            "window_frames": len(win),
                        },
                    )
                    if alert:
                        alerts.append(alert)

            # --- HAND_PROXIMITY: wrist inside another student's workspace polygon ---
            wrists = [
                (LEFT_WRIST, pose.image_landmarks[LEFT_WRIST]),
                (RIGHT_WRIST, pose.image_landmarks[RIGHT_WRIST]),
            ]
            other_desks: List[Tuple[int, np.ndarray]] = [
                (other_ws.person_id, other_ws.polygon)
                for other_ws in all_workspaces
                if other_ws.person_id != pid
            ]

            for wrist_name, wrist_pt in wrists:
                if pose.landmarks[wrist_name, 2] < 0.5:
                    continue
                for other_pid, other_poly in other_desks:
                    breach = point_near_polygon(
                        wrist_pt, other_poly, self.hand_proximity_margin_px
                    )
                    key = f"HAND_PROXIMITY:{pid}:{wrist_name}:{other_pid}"
                    if self._smoother.update(key, breach):
                        conf = 0.85 if point_in_polygon(wrist_pt, other_poly) else 0.6
                        alert = self._maybe_emit(
                            "HAND_PROXIMITY",
                            pid,
                            timestamp_sec,
                            conf,
                            {
                                "wrist": "left" if wrist_name == LEFT_WRIST else "right",
                                "breached_desk_id": other_pid,
                            },
                            cooldown_key=("HAND_PROXIMITY", pid, other_pid),
                        )
                        if alert:
                            alerts.append(alert)

        # --- OBJECT_DETECTED: phone / paper / laptop ---
        for obj in objects:
            if obj.confidence < self.object_confidence_min:
                continue
            obj_type = OBJECT_CLASS_MAP.get(obj.class_id, obj.class_name)
            key = f"OBJECT:{obj_type}"
            if self._smoother.update(key, True):
                cx = (obj.bbox[0] + obj.bbox[2]) / 2.0
                cy = (obj.bbox[1] + obj.bbox[3]) / 2.0
                nearest_pid = _nearest_workspace(cx, cy, workspaces)
                alert = self._maybe_emit(
                    "OBJECT_DETECTED",
                    nearest_pid,
                    timestamp_sec,
                    obj.confidence,
                    {
                        "object_type": obj_type,
                        "bbox": [round(float(v), 1) for v in obj.bbox],
                    },
                    cooldown_key=("OBJECT_DETECTED", nearest_pid, obj_type),
                )
                if alert:
                    alerts.append(alert)

        return alerts

    def _update_yaw_baseline(self, person_id: int, yaw_deg: float) -> float:
        alpha = self.head_yaw_baseline_alpha
        if person_id not in self._yaw_baseline:
            self._yaw_baseline[person_id] = yaw_deg
        else:
            base = self._yaw_baseline[person_id]
            self._yaw_baseline[person_id] = alpha * base + (1.0 - alpha) * yaw_deg
        return self._yaw_baseline[person_id]

    def _prune_person_state(self, active_ids: set) -> None:
        if len(self._yaw_baseline) <= self.max_persons:
            return
        stale = [pid for pid in self._yaw_baseline if pid not in active_ids]
        for pid in stale[: len(self._yaw_baseline) - self.max_persons]:
            self._yaw_baseline.pop(pid, None)
            self._yaw_windows.pop(pid, None)

    def _maybe_emit(
        self,
        alert_type: str,
        person_id: int,
        timestamp_sec: float,
        confidence: float,
        details: Dict,
        cooldown_key: Optional[Tuple] = None,
    ) -> Optional[RuleAlert]:
        key = cooldown_key if cooldown_key is not None else (alert_type, person_id)
        last = self._last_alert.get(key, -1e9)
        if timestamp_sec - last < self.alert_cooldown_sec:
            return None
        confidence = max(0.0, min(1.0, float(confidence)))
        if len(self._last_alert) >= self._max_cooldown_keys:
            oldest = min(self._last_alert, key=self._last_alert.get)
            self._last_alert.pop(oldest, None)
        self._last_alert[key] = timestamp_sec
        return RuleAlert(
            alert_type=alert_type,
            person_id=person_id,
            confidence=round(float(confidence), 3),
            timestamp_sec=timestamp_sec,
            details=details,
        )


def _nearest_workspace(x: float, y: float, workspaces: List[WorkspaceROI]) -> int:
    if not workspaces:
        return 0
    best = min(
        workspaces,
        key=lambda ws: np.hypot(
            x - ws.polygon[:, 0].mean(),
            y - ws.polygon[:, 1].mean(),
        ),
    )
    return best.person_id
