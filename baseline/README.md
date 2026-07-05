# CSE498R Full Proctoring Pipeline

Python implementation for **Proposal v2.2 Phases A–E**: workspace segmentation, IoU tracking, multi-ROI pose, rule + ST-GCN alerts, snapshots, and remote telemetry.

## Architecture

```
capture/     → OpenCV webcam / RTSP / file input
detection/   → YOLOv8n person + object cues (phone, paper, laptop)
tracking/    → IoU tracker — persistent person_id + desk ROI
pose/        → MediaPipe per-ROI pose + solvePnP head yaw
rules/       → HEAD_YAW, HAND_PROXIMITY, OBJECT_DETECTED heuristics
stgcn/       → ST-GCN multimodal classifier (enabled by default)
snapshots/   → 4 s ring buffer → JPEG on alert
telemetry/   → Compact JSON + HTTP/WebSocket to backend
pipeline.py  → ProctoringPipeline orchestrator
```

## Quick start

```bash
pip install -r reproducibility/constraints.txt
python -m pytest baseline/tests/ -v
python baseline/run_baseline.py --demo --max-frames 60
```

Disable ST-GCN for rule-only mode: set `stgcn.enabled: false` in `config.yaml`.
