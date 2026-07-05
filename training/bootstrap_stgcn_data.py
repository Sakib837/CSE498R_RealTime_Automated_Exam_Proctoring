#!/usr/bin/env python3
"""Bootstrap synthetic ST-GCN training sequences when real labels are unavailable."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from baseline.stgcn.graph import NUM_NODES


def bootstrap_synthetic_sequences(sequences_dir: Path, labels_csv: Path, n_per_class: int = 20) -> None:
    sequences_dir.mkdir(parents=True, exist_ok=True)
    labels_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    rng = np.random.default_rng(42)
    for label_name, label_val in [("non_cheating", 0), ("cheating", 1)]:
        for i in range(n_per_class):
            wid = f"synth_{label_name}_{i:03d}"
            skel = rng.normal(0, 0.1, (90, NUM_NODES, 3)).astype(np.float32)
            if label_val == 1:
                skel[:, 0, 0] += rng.uniform(0.3, 0.8)  # gaze-away proxy in nose x
            gaze = rng.normal(0, 0.1, (90, 2)).astype(np.float32)
            if label_val == 1:
                gaze[:, 0] += rng.uniform(0.4, 1.0)
            objects = np.zeros((90, 3), dtype=np.float32)
            if label_val == 1 and i % 3 == 0:
                objects[:, 0] = rng.uniform(0.5, 0.9)

            seq_path = sequences_dir / f"{wid}.npz"
            np.savez_compressed(seq_path, skeleton=skel, gaze=gaze, objects=objects)
            rows.append({
                "window_id": wid,
                "camera_id": "synthetic",
                "start_sec": str(i * 3.0),
                "end_sec": str(i * 3.0 + 3.0),
                "person_id": "0",
                "label": label_name,
                "cheat_type": "GAZE_AWAY" if label_val else "",
                "annotator": "bootstrap",
                "notes": "synthetic bootstrap for pipeline validation",
                "sequence_path": seq_path.name,
            })

    fieldnames = [
        "window_id", "camera_id", "start_sec", "end_sec", "person_id",
        "label", "cheat_type", "annotator", "notes", "sequence_path",
    ]
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Bootstrap: {len(rows)} sequences -> {sequences_dir}")


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent.parent
    bootstrap_synthetic_sequences(root / "Dataset" / "sequences", root / "Dataset" / "labels" / "cheat_windows.csv")
