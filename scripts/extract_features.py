#!/usr/bin/env python
"""Extract Mel-spectrogram features for every row in a metadata CSV.

Loads each referenced audio file, segments it, computes log-Mel features
per segment, and saves them as .pt tensor files under an output directory,
mirroring the source split structure. Useful for caching features ahead of
training so the training loop doesn't recompute them every epoch.

Usage:
    python scripts/extract_features.py \
        --config configs/baseline.yaml \
        --output-dir data/features
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neural_audio.datasets.audio_dataset import AudioSegmentDataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/features"))
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"]
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    audio_cfg = config["audio"]
    seg_cfg = config["segmentation"]
    feat_cfg = config["features"]
    data_cfg = config["data"]

    total_written = 0
    for split in args.splits:
        dataset = AudioSegmentDataset(
            metadata_csv=data_cfg["metadata_csv"],
            split=split,
            sample_rate=audio_cfg["sample_rate"],
            mono=audio_cfg["mono"],
            normalize=audio_cfg["normalize"],
            clip_duration_seconds=seg_cfg["clip_duration_seconds"],
            hop_duration_seconds=seg_cfg.get("hop_duration_seconds"),
            pad_incomplete=seg_cfg["pad_incomplete"],
            n_fft=feat_cfg["n_fft"],
            hop_length=feat_cfg["hop_length"],
            win_length=feat_cfg.get("win_length"),
            n_mels=feat_cfg["n_mels"],
            f_min=feat_cfg["f_min"],
            f_max=feat_cfg.get("f_max"),
            path_column=data_cfg["path_column"],
            label_column=data_cfg["label_column"],
            split_column=data_cfg["split_column"],
        )

        split_dir = args.output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for i in range(len(dataset)):
            item = dataset[i]
            out_path = split_dir / f"{i:06d}.pt"
            torch.save(item, out_path)
            total_written += 1

        print(f"[{split}] wrote {len(dataset)} feature files to {split_dir}")

    print(f"Done. Total feature files written: {total_written}")


if __name__ == "__main__":
    main()
