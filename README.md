# CSE498R Real-Time Automated Exam Proctoring

Research prototype and reproducible artifact for **CSE498R**: real-time exam proctoring with YOLO workspace detection, MediaPipe pose/head-pose, IoU tracking, rule-based heuristics, and multimodal ST-GCN classification — integrated with a FastAPI backend and React monitoring dashboard.

**Author:** Md. Nazmul Hasan Sakib  
**Proposal:** v2.2 (see `Proposal/Proposal v2.2.txt`)

---

## System overview

```
RTSP / webcam / file
        │
        ▼
┌───────────────────────────────────────┐
│  baseline/  ProctoringPipeline        │
│  YOLO → IoU track → MediaPipe pose    │
│  Rules + ST-GCN → compact telemetry   │
│  Snapshot ring buffer (3–4 s)         │
└───────────────┬───────────────────────┘
                │ HTTP / WebSocket
                ▼
┌───────────────────────────────────────┐
│  backend/  FastAPI + PostgreSQL       │
│  ingest, persist, live WS, export     │
└───────────────┬───────────────────────┘
                │ REST + WebSocket
                ▼
┌───────────────────────────────────────┐
│  dashboard/  React (Vite)             │
│  live alerts, filters, snapshots,     │
│  CSV/JSON export                      │
└───────────────────────────────────────┘
```

### Stack (unchanged from research plan)

| Layer | Technology |
|-------|------------|
| Inference | Python, OpenCV, Ultralytics YOLOv8, MediaPipe, PyTorch ST-GCN |
| Backend | FastAPI, SQLAlchemy, PostgreSQL (Docker) |
| Frontend | React 18, Vite |
| Training | `training/` scripts for YOLO + ST-GCN |

> **Note:** Proposal v2.1 originally described a C++ Drogon edge engine as the long-term performance target. This repository ships the **Python reference implementation** that matches Phases A–E for reproducibility and paper experiments. C++ porting remains future work (Phase F+).

---

## Quick start

### 1. Dependencies

```bash
pip install -r reproducibility/constraints.txt
pip install -r backend/requirements.txt
```

### 2. Tests

```bash
python -m pytest baseline/tests/ backend/tests/ -v
```

### 3. Run pipeline (demo video or webcam)

```bash
python baseline/run_baseline.py --demo --max-frames 90 --output baseline/test_data/output
```

Full model defaults (`baseline/config.yaml`): ST-GCN **enabled**, tracking **enabled**, snapshots **enabled**, backend URL `http://localhost:8000`.

### 4. Backend + database

```bash
cd backend && docker compose up -d
cd .. && python backend/run.py
```

### 5. Dashboard

```bash
cd dashboard && npm install && npm run dev
```

Open http://localhost:5173 — live WebSocket feed from http://localhost:8000.

### 6. End-to-end with telemetry

With backend running:

```bash
python baseline/run_baseline.py --demo --max-frames 120 --camera-id cam1
```

Alerts appear in the dashboard and PostgreSQL.

---

## Configuration

`baseline/config.yaml` controls capture resolution, detection thresholds, rule heuristics, ST-GCN, tracking, telemetry, and snapshots.

| Section | Purpose |
|---------|---------|
| `capture` | Resolution, FPS cap |
| `detection` | YOLO model, confidence, object classes |
| `pose` | MediaPipe thresholds |
| `rules` | Head yaw, hand proximity, temporal smoothing |
| `stgcn` | Multimodal classifier (full ablation by default) |
| `tracking` | IoU person/desk persistence |
| `telemetry` | Payload limits, `backend_url`, optional `api_key` |
| `snapshots` | Ring buffer duration, JPEG output directory |

Environment variables (backend):

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | `postgresql://proctor:proctor_dev_only@localhost:5432/proctoring` | PostgreSQL |
| `PROCTOR_API_KEY` | _(empty)_ | Ingest + read auth when set |
| `CORS_ORIGINS` | `http://localhost:5173` | Dashboard CORS |
| `SNAPSHOT_ROOT` | `baseline/snapshots` | Snapshot file root |

---

## Project layout

```
CSE498R_RealTime_Automated_Exam_Proctoring/
├── baseline/           # Full inference pipeline (Phases A–E)
│   ├── capture/        # OpenCV frame sources
│   ├── detection/      # YOLO workspace + objects
│   ├── tracking/       # IoU tracker
│   ├── pose/           # MediaPipe + head pose
│   ├── rules/          # Heuristic anomaly engine
│   ├── stgcn/          # ST-GCN model + scorer
│   ├── snapshots/      # Alert snapshot ring buffer
│   ├── telemetry/      # Compact JSON + remote client
│   ├── models/         # ST-GCN checkpoints
│   └── config.yaml     # Full-model defaults
├── backend/            # FastAPI service
├── dashboard/          # React monitoring UI
├── training/           # YOLO + ST-GCN training scripts
├── Dataset/            # Download scripts, labeling guides
├── reproducibility/    # Pinned deps, reproduction steps
└── Proposal/           # v2.2, v3.0 documents
```

---

## Security

- Set `PROCTOR_API_KEY` before any network exposure.
- Change the default PostgreSQL password in `backend/docker-compose.yml`.
- Telemetry stores bbox metadata — anonymize for production deployments.
- Snapshot paths are validated to prevent directory traversal.

---

## Training & reproducibility

See `reproducibility/README.md` for dataset download, ST-GCN ablations, and GPU training commands.

---

## License & ethics

For academic research use. Obtain consent before processing real exam footage. Document limitations and false-positive rates in any published work.
