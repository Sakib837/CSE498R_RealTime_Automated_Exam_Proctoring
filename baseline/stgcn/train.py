#!/usr/bin/env python3
"""Train ST-GCN classifier on labeled cheat windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.stgcn.dataset import CheatWindowDataset
from baseline.stgcn.model import STGCNClassifier


def train_epoch(model, loader, optimizer, criterion, device, use_gaze, use_objects):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        sk = batch["skeleton"].to(device)
        gz = batch["gaze"].to(device) if use_gaze else None
        ob = batch["objects"].to(device) if use_objects else None
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(sk, gz, ob)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device, use_gaze, use_objects):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        sk = batch["skeleton"].to(device)
        gz = batch["gaze"].to(device) if use_gaze else None
        ob = batch["objects"].to(device) if use_objects else None
        labels = batch["label"].to(device)
        logits = model(sk, gz, ob)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ST-GCN cheat classifier")
    parser.add_argument("--labels", type=Path, default=ROOT / "Dataset" / "labels" / "cheat_windows.csv")
    parser.add_argument("--sequences", type=Path, default=ROOT / "Dataset" / "sequences")
    parser.add_argument("--output", type=Path, default=ROOT / "baseline" / "models")
    parser.add_argument("--ablation", choices=["skeleton", "skeleton_gaze", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sequence-frames", type=int, default=90)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )

    use_gaze = args.ablation in ("skeleton_gaze", "full")
    use_objects = args.ablation == "full"

    dataset = CheatWindowDataset(
        args.labels,
        args.sequences,
        sequence_frames=args.sequence_frames,
        use_gaze=use_gaze,
        use_objects=use_objects,
    )

    if len(dataset) < 4:
        print(f"Insufficient labeled sequences ({len(dataset)}). Generating synthetic bootstrap...")
        from training.bootstrap_stgcn_data import bootstrap_synthetic_sequences

        bootstrap_synthetic_sequences(args.sequences, args.labels)
        dataset = CheatWindowDataset(
            args.labels, args.sequences, sequence_frames=args.sequence_frames,
            use_gaze=use_gaze, use_objects=use_objects,
        )

    n_val = max(1, len(dataset) // 5)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = STGCNClassifier.ablation_config(args.ablation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_acc = 0.0
    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output / f"stgcn_{args.ablation}.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, use_gaze, use_objects
        )
        va_loss, va_acc = eval_epoch(
            model, val_loader, criterion, device, use_gaze, use_objects
        )
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
        print(f"Epoch {epoch:3d}  train_loss={tr_loss:.4f} acc={tr_acc:.3f}  val_loss={va_loss:.4f} acc={va_acc:.3f}")
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(), "ablation_mode": args.ablation}, ckpt_path)

    metrics_path = args.output / f"stgcn_{args.ablation}_metrics.json"
    metrics_path.write_text(json.dumps({"best_val_acc": best_acc, "history": history}, indent=2), encoding="utf-8")
    print(f"Saved checkpoint: {ckpt_path}  best_val_acc={best_acc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
