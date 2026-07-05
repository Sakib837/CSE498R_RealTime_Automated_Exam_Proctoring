# CSE498R Reproducibility Package

Reproduce the baseline pipeline, ST-GCN ablations, and backend stack.

## Requirements

- Python 3.10+
- Optional: Docker (PostgreSQL), Node 18+ (dashboard), CUDA GPU (full training)

## Quick Start

```bash
# 1. Install pinned dependencies
pip install -r reproducibility/constraints.txt
pip install -r backend/requirements.txt

# 2. Run unit tests
python -m pytest baseline/tests/ backend/tests/ -v

# 3. Download available datasets (HF + videos; Kaggle needs token)
python Dataset/download_datasets.py

# 4. Bootstrap ST-GCN sequences and train ablations
python training/prepare_stgcn_sequences.py
python baseline/stgcn/ablation.py

# 5. Run baseline pipeline
python baseline/run_baseline.py --demo --max-frames 60 --output baseline/test_data/output

# 6. Start backend (requires PostgreSQL)
cd backend && docker compose up -d
cd .. && python backend/run.py

# 7. Dashboard (separate terminal)
cd dashboard && npm install && npm run dev
```

## GPU Training

```bash
# Full SCB YOLOv8 (50 epochs, all images)
python training/train_scb_yolov8.py --epochs 50 --device cuda

# ST-GCN on labeled windows
python training/train_stgcn.py --ablation full --epochs 30 --device cuda
```

## Artifact Checksums

After training, record SHA256:

```bash
# Windows PowerShell
Get-FileHash baseline/models/stgcn_full.pt -Algorithm SHA256
Get-FileHash training/output/scb_yolov8_full/train/weights/best.pt -Algorithm SHA256
```

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | `postgresql://proctor:proctor_dev_only@localhost:5432/proctoring` | PostgreSQL |
| `PROCTOR_API_KEY` | _(empty)_ | Ingest authentication |
| `CORS_ORIGINS` | `http://localhost:5173` | Dashboard CORS |

## Labeling

See `Dataset/LABELING_TAXONOMY.md` and `Dataset/MOCK_EXAM_RECORDING_SCHEDULE.md`.

## Security Notes

- Change `proctor_dev_only` password before any network exposure.
- Set `PROCTOR_API_KEY` in production.
- Telemetry contains bbox coordinates — anonymize for production.
