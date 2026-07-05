# CSE498R Labeling Taxonomy

**Version:** 1.0  
**Date:** 2026-07-03  
**Tools:** CVAT (preferred), Label Studio, or CSV + frame timestamps

---

## 1. Primary Unit: 3-Second Cheat Window

All classification metrics use **3-second event windows** aligned with proposal Phase D/E.

| Field | Type | Description |
|-------|------|-------------|
| `window_id` | string | Unique ID, e.g. `cam01_20260715_143022_w003` |
| `camera_id` | string | Camera identifier |
| `start_sec` | float | Window start (video timeline) |
| `end_sec` | float | Window end (`start_sec + 3.0`) |
| `person_id` | int | Tracked person ID (Phase C tracker) |
| `label` | enum | `cheating` \| `non_cheating` \| `ambiguous` |
| `cheat_type` | enum[] | See §2 (multi-label allowed) |
| `annotator` | string | Initials or username |
| `notes` | string | Optional free text |

**Ambiguous** windows are excluded from F1/ROC but retained for error analysis.

---

## 2. Cheat-Type Taxonomy (Multi-Label)

| Code | Name | Visual Cues | Rule / Model Cue |
|------|------|-------------|------------------|
| `GAZE_AWAY` | Sustained off-desk gaze | Head yaw/pitch away from workspace ≥3s | `HEAD_YAW` |
| `PEER_GLANCE` | Looking at neighbor's desk | Head toward adjacent workspace | `HEAD_YAW` + desk geometry |
| `HAND_BREACH` | Hand in neighbor workspace | Wrist inside another desk polygon | `HAND_PROXIMITY` |
| `OBJECT_PHONE` | Phone visible | YOLO cell phone in/near workspace | `OBJECT_DETECTED` |
| `OBJECT_PAPER` | Unauthorized paper/chit | YOLO book/paper-like object | `OBJECT_DETECTED` |
| `OBJECT_LAPTOP` | Unauthorized device | YOLO laptop | `OBJECT_DETECTED` |
| `PASS_OBJECT` | Passing item between desks | Hand breach + object motion | ST-GCN fusion |
| `LIP_SYNC` | Lip/mouth cheating cues | Mendeley lip classes | Future Face Landmarker |
| `OTHER` | Unlisted cheat behavior | — | Manual review |

---

## 3. Spatial Labels (Per Frame, Optional)

For detection/segmentation training (SCB YOLO, desk ROI):

| Class | BBox/Polygon | Source Dataset |
|-------|--------------|----------------|
| `person` | BBox | COCO / SCB |
| `desk_workspace` | Polygon | Heuristic or manual |
| `phone` | BBox | COCO / Mendeley |
| `paper` | BBox | Mendeley / manual |
| `BowHead` | BBox | SCB (behavior proxy) |
| `TurnHead` | BBox | SCB (behavior proxy) |
| `hand-raising` | BBox | SCB |
| `read` / `write` | BBox | SCB |

**Note:** SCB behavior classes are **proxies** for cheating research — map `TurnHead` → `GAZE_AWAY` proxy only when documenting limitations.

---

## 4. ST-GCN Sequence Labels

For Phase D training, each window exports:

```json
{
  "person_id": 2,
  "start_sec": 45.0,
  "end_sec": 48.0,
  "label": 1,
  "modalities": {
    "skeleton": true,
    "gaze": true,
    "objects": true
  },
  "sequence_path": "sequences/cam01_p2_045.npz"
}
```

| `label` | Meaning |
|---------|---------|
| `0` | Non-cheating |
| `1` | Cheating (any cheat_type in §2) |

**Ablation flags** (`modalities`) record which input channels were enabled during training.

---

## 5. Mendeley → Cheat-Type Mapping

Mendeley cheating scenario (13 classes) maps to our taxonomy:

| Mendeley Class (approx.) | Maps To |
|--------------------------|---------|
| Head pose / turn variants | `GAZE_AWAY`, `PEER_GLANCE` |
| Gaze direction classes | `GAZE_AWAY` |
| Lip movement classes | `LIP_SYNC` |
| Object-related classes | `OBJECT_PHONE`, `OBJECT_PAPER` |

Full mapping table to be completed after manual dataset inspection in `Dataset/mendeley_cheating_scenario/`.

---

## 6. Quality Rules

1. **Inter-annotator:** 10% double-label; target Cohen's κ ≥ 0.75 on cheat windows.
2. **Minimum evidence:** Cheating label requires visible cue in ≥2 of 3 seconds.
3. **No face storage:** Label from video review; export coordinates only if ethics-approved.
4. **Train/val/test split:** By **session** (not frame) to prevent leakage.

---

## 7. Export Formats

| Format | Path | Use |
|--------|------|-----|
| CSV windows | `Dataset/labels/cheat_windows.csv` | Primary metric |
| CVAT XML | `Dataset/labels/cvat/` | Video annotation |
| YOLO txt | `Dataset/scb_yolo_prepared/` | Detection training |
| NPZ sequences | `Dataset/sequences/` | ST-GCN training |

### CSV Header

```csv
window_id,camera_id,start_sec,end_sec,person_id,label,cheat_type,annotator,notes
```

---

## 8. Mock Exam Session Labels

Controlled mock exams use scripted scenarios:

| Scenario ID | Script | Expected Label |
|-------------|--------|----------------|
| `M1` | Normal exam, eyes on paper | `non_cheating` |
| `M2` | Look at neighbor desk 5s | `cheating` / `PEER_GLANCE` |
| `M3` | Phone under desk | `cheating` / `OBJECT_PHONE` |
| `M4` | Pass note to adjacent desk | `cheating` / `PASS_OBJECT` |
| `M5` | Stretch, look around briefly (<2s) | `non_cheating` |

See `MOCK_EXAM_RECORDING_SCHEDULE.md` for session plan.
