#!/usr/bin/env python3
"""Run ST-GCN ablation experiments: skeleton → +gaze → +objects."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> int:
    output_dir = ROOT / "baseline" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for mode in ("skeleton", "skeleton_gaze", "full"):
        print(f"\n=== Ablation: {mode} ===")
        cmd = [
            sys.executable,
            str(ROOT / "baseline" / "stgcn" / "train.py"),
            "--ablation", mode,
            "--epochs", "20",
            "--output", str(output_dir),
        ]
        proc = subprocess.run(cmd, capture_output=False)
        metrics_file = output_dir / f"stgcn_{mode}_metrics.json"
        if metrics_file.exists():
            results[mode] = json.loads(metrics_file.read_text(encoding="utf-8"))
        results[mode] = results.get(mode, {"status": "failed" if proc.returncode else "ok"})

    report = ROOT / "baseline" / "models" / "ablation_results.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAblation report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
