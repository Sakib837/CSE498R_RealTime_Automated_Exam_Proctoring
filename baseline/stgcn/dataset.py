"""ST-GCN training dataset from labeled cheat windows."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from baseline.stgcn.graph import NUM_NODES, extract_upper_body


class CheatWindowDataset(Dataset):
    """Load NPZ sequences with labels from cheat_windows.csv."""

    def __init__(
        self,
        labels_csv: Path,
        sequences_dir: Path,
        sequence_frames: int = 90,
        use_gaze: bool = True,
        use_objects: bool = True,
    ) -> None:
        self.sequence_frames = sequence_frames
        self.use_gaze = use_gaze
        self.use_objects = use_objects
        self.samples: List[Tuple[Path, int]] = []

        if not labels_csv.exists():
            return

        with open(labels_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label_str = row.get("label", "").strip().lower()
                if label_str in ("ambiguous", ""):
                    continue
                label = 1 if label_str == "cheating" else 0
                seq_name = row.get("sequence_path", "").strip()
                if not seq_name:
                    wid = row.get("window_id", "unknown")
                    pid = row.get("person_id", "0")
                    start = row.get("start_sec", "0").replace(".", "_")
                    seq_name = f"{wid}_p{pid}_{start}.npz"
                seq_path = sequences_dir / Path(seq_name).name
                if seq_path.exists():
                    self.samples.append((seq_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, label = self.samples[idx]
        data = np.load(path)
        skel = data["skeleton"].astype(np.float32)
        if skel.shape[1] == 33:
            skel = np.stack([extract_upper_body(f) for f in skel], axis=0)

        skel = _pad_sequence(skel, self.sequence_frames)
        gaze = _pad_sequence(data.get("gaze", np.zeros((skel.shape[0], 2))), self.sequence_frames, 2)
        objects = _pad_sequence(data.get("objects", np.zeros((skel.shape[0], 3))), self.sequence_frames, 3)

        return {
            "skeleton": torch.tensor(skel, dtype=torch.float32),
            "gaze": torch.tensor(gaze, dtype=torch.float32),
            "objects": torch.tensor(objects, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
        }


def _pad_sequence(arr: np.ndarray, target_len: int, dim: Optional[int] = None) -> np.ndarray:
    if arr.ndim == 3:
        t, n, c = arr.shape
        out = np.zeros((target_len, n, c), dtype=np.float32)
        if t >= target_len:
            out[:] = arr[-target_len:]
        else:
            out[-t:] = arr
        return out

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    t, d = arr.shape[0], arr.shape[1] if arr.ndim > 1 else 1
    if dim is not None:
        d = dim
        if arr.shape[-1] != dim:
            padded = np.zeros((t, dim), dtype=np.float32)
            padded[:, : arr.shape[-1]] = arr
            arr = padded
    out = np.zeros((target_len, d if arr.ndim > 1 else 1), dtype=np.float32)
    if t >= target_len:
        out[:] = arr[-target_len:]
    else:
        out[-t:] = arr
    return out.reshape(target_len, -1) if arr.ndim > 1 else out.squeeze(-1)
