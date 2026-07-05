#!/usr/bin/env python3
"""CLI entry point for the CSE498R full proctoring pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as script from repo root or baseline/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.pipeline import ProctoringPipeline, load_config
from baseline.validation import validate_config_path, validate_source, sanitize_camera_id, validate_max_frames, validate_output_dir, sanitize_log_source


def _default_demo_source() -> str:
    candidates = [
        ROOT / "Dataset" / "videos" / "people-detection.mp4",
        ROOT / "baseline" / "test_data" / "synthetic_demo.mp4",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "0"  # webcam fallback


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CSE498R full exam proctoring pipeline (Proposal v2.2)"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Webcam index (0), video file path, or RTSP URL",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo on Dataset video or webcam",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames processed")
    parser.add_argument("--display", action="store_true", help="Show live preview window")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--camera-id", default="default", help="Camera identifier for telemetry")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write alerts JSONL and stats JSON to this directory",
    )
    args = parser.parse_args()

    try:
        config_path = validate_config_path(args.config)
        source = args.source
        if args.demo or source is None:
            source = _default_demo_source()
            print(f"Demo mode — source: {sanitize_log_source(source)}")
        source = validate_source(source)
        max_frames = validate_max_frames(args.max_frames)
        output_dir = validate_output_dir(args.output)
        config = load_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    pipeline = ProctoringPipeline(
        config=config,
        camera_id=sanitize_camera_id(args.camera_id),
    )

    try:
        stats = pipeline.run(source=source, max_frames=max_frames, display=args.display)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        pipeline.close()

    print("\n--- Proctoring run complete ---")
    print(f"  Frames processed : {stats.frames_processed}")
    print(f"  Alerts emitted   : {stats.alerts_emitted}")
    print(f"  Avg latency (ms) : {stats.avg_latency_ms}")
    print(f"  Avg FPS          : {stats.avg_fps}")
    print(f"  Max payload (B)  : {stats.max_payload_bytes}")
    if pipeline._remote_client is not None:
        print(f"  Remote dropped   : {pipeline._remote_client._dropped}")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        pipeline.telemetry.export_jsonl(str(output_dir / "alerts.jsonl"))
        with open(output_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(stats.to_dict(), f, indent=2)
        print(f"  Output written to {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
