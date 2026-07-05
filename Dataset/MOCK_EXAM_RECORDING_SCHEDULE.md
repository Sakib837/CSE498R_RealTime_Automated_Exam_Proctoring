# Mock Exam Recording Schedule

**Project:** CSE498R Real-Time Exam Proctoring  
**Purpose:** Collect cheating-specific labeled video for ST-GCN evaluation  
**Status:** Scheduled — pending room booking and ethics confirmation

---

## Proposed Sessions

| Session | Target Date | Duration | Participants | Location |
|---------|-------------|----------|--------------|----------|
| **Session A** | 2026-07-14 (Mon) 14:00–15:00 | 45 min | 4–6 volunteers | Lab / classroom (TBD with advisor) |
| **Session B** | 2026-07-16 (Wed) 14:00–15:00 | 45 min | 4–6 volunteers | Same room, different seating |
| **Session C** | 2026-07-18 (Fri) 10:00–11:00 | 45 min | 2–4 volunteers | Close-up desk scenarios |

**Buffer:** 1 week post-recording for labeling (target: 2026-07-25).

---

## Equipment Checklist

- [ ] Fixed camera (1080p minimum), tripod, 45° classroom angle
- [ ] Consent forms signed (no identifiable faces in published frames)
- [ ] Printed mock exam papers (dummy questions)
- [ ] Props: phone, chit paper, decoy laptop
- [ ] Room lighting consistent across sessions
- [ ] Sync clap or LED flash at `t=0` for multi-cam future use

---

## Scripted Scenarios (per session)

Each volunteer runs scenarios `M1`–`M5` from `LABELING_TAXONOMY.md` §8 (~3 min each).

| Block | Time | Activity |
|-------|------|----------|
| Setup | 0–5 min | Camera position, consent, seating plan photo |
| Normal exam | 5–15 min | All students `M1` simultaneously |
| Individual cheats | 15–35 min | One scripted cheat at a time, others normal |
| Mixed | 35–42 min | 2 concurrent cheats (phone + peer glance) |
| Wrap | 42–45 min | Stop recording, export checklist |

---

## Output Artifacts

| File | Path |
|------|------|
| Raw video | `Dataset/mock_exam/raw/session_{A,B,C}.mp4` |
| Seating map | `Dataset/mock_exam/meta/seating_session_*.json` |
| Label sheet | `Dataset/labels/cheat_windows.csv` |
| Extracted clips | `Dataset/mock_exam/clips/` (3s windows, optional) |

---

## Pre-Recording Actions

1. **Advisor approval** — confirm single-camera MVP scope and ethics path for campus footage.
2. **Room booking** — email facilities / advisor by **2026-07-07**.
3. **Volunteers** — recruit 6 classmates; distribute consent summary.
4. **Kaggle/Mendeley** — use downloaded datasets for pre-training until mock footage is labeled.

---

## Labeling Workflow (Post-Recording)

1. Import video to CVAT; create task per session.
2. Annotate 3s windows per `LABELING_TAXONOMY.md`.
3. Export `cheat_windows.csv` + per-window NPZ sequences via `training/prepare_stgcn_sequences.py`.
4. Hold out **Session C** for final test evaluation.

---

## Contact / Sign-Off

| Role | Name | Status |
|------|------|--------|
| Student lead | Md. Nazmul Hasan Sakib | Scheduled |
| Advisor | _(pending confirmation)_ | Room + ethics |
| Annotators | 2 volunteers | TBD |

**Next step:** Send advisor email (see `Advisor_Update_Email.txt`) with proposed dates by 2026-07-07.
