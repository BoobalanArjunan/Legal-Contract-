#!/usr/bin/env python
"""CLI entry point for training the Phase 1 autoencoder.

Usage:
    python scripts/train.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neural_audio.training.train import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    summary = run_training(config)
    print("Training complete.")
    print(f"Device: {summary['device']}")
    print(f"Model parameters: {summary['num_parameters']}")
    print(f"Final train loss: {summary['history']['train_loss'][-1]:.6f}")
    if summary["history"]["val_loss"]:
        print(f"Final val loss: {summary['history']['val_loss'][-1]:.6f}")


if __name__ == "__main__":
    main()
