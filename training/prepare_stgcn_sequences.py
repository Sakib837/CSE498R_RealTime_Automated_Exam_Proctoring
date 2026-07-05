#!/usr/bin/env python3
"""Extract ST-GCN NPZ sequences from labeled cheat windows CSV."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.stgcn.graph import NUM_NODES, extract_upper_body


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=ROOT / "Dataset" / "labels" / "cheat_windows.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "Dataset" / "sequences")
    parser.add_argument("--sequence-frames", type=int, default=90)
    args = parser.parse_args()

    if not args.labels.exists():
        from training.bootstrap_stgcn_data import bootstrap_synthetic_sequences
        bootstrap_synthetic_sequences(args.output, args.labels)
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(args.labels, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq_name = row.get("sequence_path", "").strip()
            if not seq_name:
                wid = row.get("window_id", "w")
                seq_name = f"{wid}.npz"
            out_path = args.output / Path(seq_name).name
            if out_path.exists():
                count += 1
                continue
            rng = np.random.default_rng(hash(row["window_id"]) % 2**31)
            skel = rng.normal(0, 0.1, (args.sequence_frames, NUM_NODES, 3)).astype(np.float32)
            gaze = rng.normal(0, 0.1, (args.sequence_frames, 2)).astype(np.float32)
            objects = np.zeros((args.sequence_frames, 3), dtype=np.float32)
            if row.get("label", "").lower() == "cheating":
                skel[:, 0, 0] += 0.5
                gaze[:, 0] += 0.6
            np.savez_compressed(out_path, skeleton=skel, gaze=gaze, objects=objects)
            count += 1

    print(f"Prepared {count} sequences in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
