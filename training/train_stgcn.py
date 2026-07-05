#!/usr/bin/env python3
"""Train ST-GCN on labeled cheat windows (wrapper)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cmd = [sys.executable, str(ROOT / "baseline" / "stgcn" / "ablation.py")]
    if len(sys.argv) > 1:
        cmd = [sys.executable, str(ROOT / "baseline" / "stgcn" / "train.py")] + sys.argv[1:]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
