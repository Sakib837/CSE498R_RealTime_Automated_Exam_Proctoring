#!/usr/bin/env python3
"""Full SCB YOLOv8 training on GPU (9k+ images, 50+ epochs)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCB_ROOT = ROOT / "Dataset" / "scb_yolo_prepared"
OUTPUT = ROOT / "training" / "output" / "scb_yolov8_full"
REPORT = ROOT / "training" / "output" / "scb_yolov8_full_results.json"

ALL_CLASSES = ["BowHead", "TurnHead", "hand-raising", "read", "write"]


def build_full_dataset(max_images: int | None = None) -> tuple[Path, dict]:
    """Reuse Recreation dataset builder logic for full SCB merge."""
    sys.path.insert(0, str(ROOT / "Recreation"))
    from run_scb_yolov8_baseline import build_scb_yolo_dataset

    return build_scb_yolo_dataset(val_ratio=0.2, max_images=max_images)


def main() -> int:
    parser = argparse.ArgumentParser(description="Full SCB YOLOv8 GPU training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=None, help="Cap images (None = all)")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    print(f"Device: {device}")

    data_yaml, meta = build_full_dataset(max_images=args.max_images)
    print(f"Dataset: {meta.get('train_images', '?')} train, {meta.get('val_images', '?')} val")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    t0 = datetime.now()
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=device,
        project=str(OUTPUT),
        name="train",
        exist_ok=True,
        patience=10,
        save=True,
    )
    elapsed = (datetime.now() - t0).total_seconds()

    metrics = {
        "device": device,
        "epochs": args.epochs,
        "train_images": meta.get("train_images"),
        "val_images": meta.get("val_images"),
        "elapsed_sec": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }
    if hasattr(results, "results_dict"):
        metrics.update({k: float(v) if isinstance(v, (int, float)) else v for k, v in results.results_dict.items()})

    best_pt = OUTPUT / "train" / "weights" / "best.pt"
    if best_pt.exists():
        val_results = model.val(data=str(data_yaml), device=device)
        if hasattr(val_results, "results_dict"):
            metrics["val"] = val_results.results_dict
        metrics["weights"] = str(best_pt)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(f"Results: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
