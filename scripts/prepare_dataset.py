#!/usr/bin/env python
"""Scan a directory of user-supplied audio files and write a metadata CSV.

This script does NOT download, scrape, or fetch any audio. It only indexes
files you already have on disk and assigns them to train/val/test splits.

Usage:
    python scripts/prepare_dataset.py \
        --audio-dir data/raw \
        --output data/metadata.csv \
        --train-ratio 0.7 --val-ratio 0.15 \
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3"}


def find_audio_files(audio_dir: Path) -> list[Path]:
    files = [
        p for p in sorted(audio_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def assign_splits(
    files: list[Path], train_ratio: float, val_ratio: float, seed: int
) -> list[tuple[Path, str]]:
    if not (0 < train_ratio < 1) or not (0 <= val_ratio < 1) or train_ratio + val_ratio >= 1:
        raise ValueError("Require 0 < train_ratio < 1, 0 <= val_ratio, train_ratio+val_ratio < 1")

    rng = random.Random(seed)
    shuffled = files.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    assignments: list[tuple[Path, str]] = []
    for i, path in enumerate(shuffled):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"
        assignments.append((path, split))
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory of audio files")
    parser.add_argument("--output", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.audio_dir.exists():
        raise FileNotFoundError(f"Audio directory does not exist: {args.audio_dir}")

    files = find_audio_files(args.audio_dir)
    if not files:
        raise RuntimeError(
            f"No audio files with extensions {sorted(SUPPORTED_EXTENSIONS)} found under {args.audio_dir}"
        )

    assignments = assign_splits(files, args.train_ratio, args.val_ratio, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_path", "label", "split"])
        for path, split in assignments:
            writer.writerow([str(path), "", split])

    counts = {"train": 0, "val": 0, "test": 0}
    for _, split in assignments:
        counts[split] += 1

    print(f"Wrote {len(assignments)} rows to {args.output}")
    print(f"Split counts: {counts}")
    print(
        "NOTE: the 'label' column was left blank. Edit the CSV to add class "
        "labels if you plan to train a downstream classifier."
    )


if __name__ == "__main__":
    main()
