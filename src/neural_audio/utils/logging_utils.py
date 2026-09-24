"""Experiment logging utilities.

Provides a single entry point for configuring Python's ``logging`` module
and for recording the metadata every experiment should carry: timestamp,
configuration, device, dataset information, model parameter count, and
training settings. This module never fabricates metrics — it only records
what is passed to it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def setup_logging(log_dir: str | Path, name: str = "experiment") -> logging.Logger:
    """Configure a logger that writes to both console and a timestamped file.

    Args:
        log_dir: Directory to write the log file into (created if missing).
        name: Logger name / log-file prefix.

    Returns:
        A configured ``logging.Logger``.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{name}_{timestamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def record_experiment_metadata(
    output_dir: str | Path,
    config: dict[str, Any],
    device: str,
    dataset_info: dict[str, Any] | None = None,
    model_info: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON record of experiment metadata for reproducibility.

    Args:
        output_dir: Directory to write ``experiment_metadata.json`` into.
        config: The full configuration dict used for this run.
        device: String identifying the compute device (e.g. "mps", "cuda", "cpu").
        dataset_info: Optional dict describing the dataset (sizes, splits, etc).
        model_info: Optional dict describing the model (parameter count, etc).

    Returns:
        Path to the written metadata file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "config": config,
        "dataset_info": dataset_info or {},
        "model_info": model_info or {},
    }

    metadata_path = output_dir / "experiment_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return metadata_path
