# CSE498R Dataset Folder

Links catalogued in [`Dataset.txt`](Dataset.txt).

## Quick start

```bash
python Dataset/download_datasets.py
```

Status report: [`download_status.md`](download_status.md)

## Currently downloaded

| Folder | Images | Source | Use |
|--------|--------|--------|-----|
| `scb_bow_turn_head/` | 2,410 | HuggingFace SCB BowHead/TurnHead | Track B pose windows, SCB YOLO |
| `scb_handrise_read_write/` | 6,864 | HuggingFace SCB hand-raising/read/write | SCB YOLO crowded classroom |
| `scb_yolo_prepared/` | 300 (train/val split) | Prepared by baseline script | YOLOv8 training yaml |
| `videos/people-detection.mp4` | — | Intel sample video | Track B FPS benchmark |

## Pending — requires your action

### Kaggle (10 datasets)

1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → API → **Create New Token**
2. Save `kaggle.json` to `%USERPROFILE%\.kaggle\kaggle.json`
3. Re-run: `python Dataset/download_datasets.py`

See also `Dataset/KAGGLE_SETUP.md` (auto-generated on first run without token).

### Mendeley cheating scenario (~15k images)

1. Visit https://data.mendeley.com/datasets/mjrfmvsh7d/1
2. Click **Download All**
3. Extract into `Dataset/mendeley_cheating_scenario/`

### Labeling & mock exam

- Taxonomy: [`LABELING_TAXONOMY.md`](LABELING_TAXONOMY.md)
- Recording schedule: [`MOCK_EXAM_RECORDING_SCHEDULE.md`](MOCK_EXAM_RECORDING_SCHEDULE.md)
- ST-GCN labels CSV: `Dataset/labels/cheat_windows.csv`
