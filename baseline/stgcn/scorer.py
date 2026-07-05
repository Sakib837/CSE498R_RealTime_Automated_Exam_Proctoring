"""ST-GCN inference scorer integrated with baseline pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from baseline.detection.yolo_detector import Detection, OBJECT_CLASS_MAP
from baseline.pose.pose_estimator import PoseEstimate
from baseline.rules.anomaly_engine import RuleAlert
from baseline.rules.skeletal_buffer import SkeletalSequenceBuffer
from baseline.stgcn.graph import NUM_NODES, extract_upper_body
from baseline.stgcn.model import STGCNClassifier
from baseline.validation import validate_model_path


@dataclass
class STGCNAlert:
    person_id: int
    confidence: float
    cheat_prob: float
    ablation_mode: str


class STGCNScorer:
    """Phase D: classify cheat windows from skeletal + gaze + object sequences."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        sequence_frames: int = 90,
        cheat_threshold: float = 0.65,
        ablation_mode: str = "full",
        device: str = "auto",
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.sequence_frames = sequence_frames
        self.cheat_threshold = cheat_threshold
        self.ablation_mode = ablation_mode

        self.model = STGCNClassifier.ablation_config(
            ablation_mode if ablation_mode in ("skeleton", "skeleton_gaze", "full") else "full",
        ).to(self.device)
        self.model.eval()

        self._gaze_buffer: Dict[int, List[np.ndarray]] = {}
        self._obj_buffer: Dict[int, List[np.ndarray]] = {}
        self._loaded = False

        if model_path:
            safe_path = validate_model_path(Path(model_path))
            if safe_path and safe_path.exists():
                self.load(safe_path)

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.model.load_state_dict(ckpt["state_dict"])
            self.ablation_mode = ckpt.get("ablation_mode", self.ablation_mode)
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()
        self._loaded = True

    def update_modalities(
        self,
        poses: List[PoseEstimate],
        objects: List[Detection],
        workspaces: list,
    ) -> None:
        active_ids = {p.person_id for p in poses}
        obj_by_person = _objects_per_person(objects, workspaces)
        for pose in poses:
            pid = pose.person_id
            gaze_vec = np.zeros(2, dtype=np.float32)
            if pose.head_pose is not None:
                gaze_vec[0] = pose.head_pose.yaw_deg / 90.0
                gaze_vec[1] = pose.head_pose.pitch_deg / 90.0
            self._gaze_buffer.setdefault(pid, []).append(gaze_vec)
            self._obj_buffer.setdefault(pid, []).append(obj_by_person.get(pid, np.zeros(3, dtype=np.float32)))
            if len(self._gaze_buffer[pid]) > self.sequence_frames:
                self._gaze_buffer[pid].pop(0)
            if len(self._obj_buffer[pid]) > self.sequence_frames:
                self._obj_buffer[pid].pop(0)
        for stale in list(self._gaze_buffer.keys()):
            if stale not in active_ids:
                self._gaze_buffer.pop(stale, None)
                self._obj_buffer.pop(stale, None)

    def score(
        self,
        skeletal_buffer: SkeletalSequenceBuffer,
        timestamp_sec: float,
    ) -> List[RuleAlert]:
        if not self._loaded:
            return []

        alerts: List[RuleAlert] = []
        for pid in skeletal_buffer.person_ids():
            seq = skeletal_buffer.get_sequence(pid)
            if seq is None or len(seq) < self.sequence_frames // 2:
                continue

            skel = np.stack([extract_upper_body(f) for f in seq[-self.sequence_frames :]], axis=0)
            if skel.shape[0] < self.sequence_frames:
                pad = np.zeros((self.sequence_frames - skel.shape[0], NUM_NODES, 3), dtype=np.float32)
                skel = np.concatenate([pad, skel], axis=0)

            gaze_arr = self._pad_modality(self._gaze_buffer.get(pid, []), 2)
            obj_arr = self._pad_modality(self._obj_buffer.get(pid, []), 3)

            with torch.no_grad():
                sk_t = torch.tensor(skel, dtype=torch.float32, device=self.device).unsqueeze(0)
                gz_t = torch.tensor(gaze_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                ob_t = torch.tensor(obj_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                logits = self.model(sk_t, gz_t, ob_t)
                probs = torch.softmax(logits, dim=-1)[0]
                cheat_prob = float(probs[1].item())

            if cheat_prob >= self.cheat_threshold:
                alerts.append(
                    RuleAlert(
                        alert_type="STGCN_CHEAT",
                        person_id=pid,
                        confidence=round(cheat_prob, 3),
                        timestamp_sec=timestamp_sec,
                        details={
                            "ablation_mode": self.ablation_mode,
                            "cheat_prob": round(cheat_prob, 3),
                            "sequence_frames": int(skel.shape[0]),
                        },
                    )
                )
        return alerts

    def _pad_modality(self, buf: List[np.ndarray], dim: int) -> np.ndarray:
        arr = np.zeros((self.sequence_frames, dim), dtype=np.float32)
        if not buf:
            return arr
        tail = buf[-self.sequence_frames :]
        arr[-len(tail) :] = np.stack(tail, axis=0)
        return arr


def _objects_per_person(
    objects: List[Detection],
    workspaces: list,
) -> Dict[int, np.ndarray]:
    scores: Dict[int, np.ndarray] = {}
    for ws in workspaces:
        scores[ws.person_id] = np.zeros(3, dtype=np.float32)

    if not workspaces:
        return scores

    for obj in objects:
        cx = (obj.bbox[0] + obj.bbox[2]) / 2.0
        cy = (obj.bbox[1] + obj.bbox[3]) / 2.0
        nearest = min(
            workspaces,
            key=lambda ws: np.hypot(cx - ws.polygon[:, 0].mean(), cy - ws.polygon[:, 1].mean()),
        )
        vec = scores.setdefault(nearest.person_id, np.zeros(3, dtype=np.float32))
        obj_type = OBJECT_CLASS_MAP.get(obj.class_id, obj.class_name)
        idx = {"phone": 0, "paper": 1, "laptop": 2}.get(obj_type, -1)
        if idx >= 0:
            vec[idx] = max(vec[idx], obj.confidence)
    return scores
