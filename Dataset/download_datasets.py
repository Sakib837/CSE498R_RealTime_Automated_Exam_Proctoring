"""
Download datasets listed in Dataset/Dataset.txt into Dataset/ subfolders.
Uses HuggingFace for SCB subsets; Kaggle when ~/.kaggle/kaggle.json exists.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINKS_FILE = ROOT / "Dataset.txt"
STATUS_JSON = ROOT / "download_status.json"
STATUS_MD = ROOT / "download_status.md"

KAGGLE_DATASETS = {
    "cctv-exam-monitor": "cctvdataset/cctv-exam-monitor-dataset",
    "classroom-student-engagement": "mustafaxgm/classroom-student-engagement-dataset",
    "classroom-data": "harinivasganjarla/classroom-data",
    "classroom-monitoring": "lunarwhite/classroom-monitoring-dataset",
    "student-classroom-behavior": "kaiyueyyds/dataset-of-student-classroom-behavior",
    "scb-05": "shreyasudaya/scb-05-dataset",
    "classroom-exam-cheating": "aneelapervez/classroom-exam-cheating-detection",
    "oep-dataset": "raajanwankhade/oep-dataset",
    "examcheating-multiv": "rimmajeed/examcheating-multiv-video-based-dataset",
    "student-cheating-behavior": "fairouzfarouq/student-cheating-behavior-dataset",
}

HF_DATASETS = [
    {
        "name": "scb_bow_turn_head",
        "repo": "wintonYF/SCB-Dataset",
        "zip": "SCB_BowTurnHead_20250509/SCB_BowTurnHead_20250509.zip",
        "yaml": "SCB_BowTurnHead_20250509/SCB_BowTurnHead_20250509.yaml",
    },
    {
        "name": "scb_handrise_read_write",
        "repo": "wintonYF/SCB-Dataset",
        "zip": "SCB5-Handrise-Read-write-2024-9-17/SCB5-Handrise-Read-write-2024-9-17.zip",
        "yaml": "SCB5-Handrise-Read-write-2024-9-17/SCB5-Handrise-Read-write-2024-9-17.yaml",
    },
]

PUBLIC_VIDEOS = [
    (
        "people-detection.mp4",
        "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4",
    ),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def download_hf_dataset(entry: dict) -> dict:
    from huggingface_hub import hf_hub_download

    dest_dir = ROOT / entry["name"]
    hf_cache = ROOT / "downloads" / "huggingface"
    zip_local = hf_hub_download(
        repo_id=entry["repo"],
        repo_type="dataset",
        filename=entry["zip"],
        local_dir=str(hf_cache),
    )
    hf_hub_download(
        repo_id=entry["repo"],
        repo_type="dataset",
        filename=entry["yaml"],
        local_dir=str(hf_cache),
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(zip_local, "r") as zf:
            zf.extractall(dest_dir)
        marker.write_text(datetime.now().isoformat(), encoding="utf-8")
    n_images = len(list(dest_dir.rglob("*.jpg")))
    return {
        "status": "ok",
        "source": f"HuggingFace {entry['repo']}",
        "path": str(dest_dir),
        "images": n_images,
    }


def download_public_videos() -> dict:
    video_dir = ROOT / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, url in PUBLIC_VIDEOS:
        dest = video_dir / name
        if dest.exists() and dest.stat().st_size > 10000:
            results[name] = {"status": "ok", "path": str(dest), "bytes": dest.stat().st_size}
            continue
        try:
            log(f"  Downloading {name}...")
            urllib.request.urlretrieve(url, dest)
            results[name] = {"status": "ok", "path": str(dest), "bytes": dest.stat().st_size}
        except Exception as exc:
            results[name] = {"status": "failed", "error": str(exc)}
    return results


def download_kaggle_dataset(slug: str, out_name: str) -> dict:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    setup_doc = ROOT / "KAGGLE_SETUP.md"
    if not kaggle_json.exists():
        if not setup_doc.exists():
            setup_doc.write_text(
                "# Kaggle API Setup\n\n"
                "1. Go to https://www.kaggle.com/settings → API → Create New Token\n"
                "2. Save `kaggle.json` to `%USERPROFILE%\\.kaggle\\kaggle.json` (Windows)\n"
                "   or `~/.kaggle/kaggle.json` (Linux/macOS)\n"
                "3. Run: `pip install kaggle`\n"
                "4. Re-run: `python Dataset/download_datasets.py`\n",
                encoding="utf-8",
            )
        return {
            "status": "skipped",
            "reason": "No ~/.kaggle/kaggle.json — see Dataset/KAGGLE_SETUP.md",
        }
    dest = ROOT / "kaggle" / out_name
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        return {"status": "ok", "path": str(dest), "note": "already present"}
    try:
        subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
            check=True,
            capture_output=True,
            text=True,
        )
        return {"status": "ok", "path": str(dest)}
    except subprocess.CalledProcessError as exc:
        return {"status": "failed", "error": (exc.stderr or exc.stdout or str(exc))[:500]}


def download_mendeley_cheating() -> dict:
    """Mendeley requires browser OAuth; record manual step."""
    dest = ROOT / "mendeley_cheating_scenario"
    if dest.exists() and any(dest.rglob("*.jpg")):
        return {"status": "ok", "path": str(dest), "images": len(list(dest.rglob("*.jpg")))}
    dest.mkdir(parents=True, exist_ok=True)
    readme = dest / "README_DOWNLOAD.txt"
    readme.write_text(
        "Manual download required:\n"
        "1. Visit https://data.mendeley.com/datasets/mjrfmvsh7d/1\n"
        "2. Click 'Download All' (CC BY 4.0, ~15k images, 13 cheat classes)\n"
        "3. Extract zip contents into this folder\n",
        encoding="utf-8",
    )
    return {
        "status": "manual_required",
        "path": str(dest),
        "url": "https://data.mendeley.com/datasets/mjrfmvsh7d/1",
    }


def write_status_md(status: dict) -> None:
    lines = [
        "# Dataset Download Status",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## HuggingFace (SCB subsets)",
        "",
    ]
    for name, info in status.get("huggingface", {}).items():
        lines.append(f"- **{name}:** {info.get('status')} — {info.get('images', '?')} images — `{info.get('path', '')}`")

    lines.extend(["", "## Public videos", ""])
    for name, info in status.get("videos", {}).items():
        lines.append(f"- **{name}:** {info.get('status')} — `{info.get('path', '')}`")

    lines.extend(["", "## Kaggle datasets", ""])
    for name, info in status.get("kaggle", {}).items():
        reason = info.get("reason") or info.get("error") or info.get("path", "")
        lines.append(f"- **{name}:** {info.get('status')} — {reason}")

    lines.extend(["", "## Mendeley", ""])
    m = status.get("mendeley", {})
    lines.append(f"- **cheating_scenario:** {m.get('status')} — {m.get('url', '')}")

    lines.extend(
        [
            "",
            "## Pending (from Dataset.txt)",
            "",
            "- PMC8434086 / Frontiers 2026 — literature only, not a dataset file",
            "- Remaining Kaggle links require `kaggle.json` API token",
            "",
        ]
    )
    STATUS_MD.write_text("\n".join(lines), encoding="utf-8")
    STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")
    log(f"Status written: {STATUS_MD}")


def main() -> dict:
    log("=== Dataset collection ===\n")
    status: dict = {"huggingface": {}, "videos": {}, "kaggle": {}, "mendeley": {}}

    for entry in HF_DATASETS:
        log(f"HuggingFace: {entry['name']}...")
        try:
            status["huggingface"][entry["name"]] = download_hf_dataset(entry)
        except Exception as exc:
            status["huggingface"][entry["name"]] = {"status": "failed", "error": str(exc)}

    log("\nPublic videos...")
    status["videos"] = download_public_videos()

    log("\nKaggle datasets...")
    for out_name, slug in KAGGLE_DATASETS.items():
        log(f"  {out_name} ({slug})...")
        status["kaggle"][out_name] = download_kaggle_dataset(slug, out_name)

    log("\nMendeley cheating scenario...")
    status["mendeley"] = download_mendeley_cheating()

    write_status_md(status)
    return status


if __name__ == "__main__":
    main()
