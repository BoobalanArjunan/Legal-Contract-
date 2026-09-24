"""Reproducibility utilities.

Sets the Python, NumPy, and PyTorch random seeds. Deterministic algorithm
flags are enabled where PyTorch supports them, but note that full bitwise
determinism is **not guaranteed on Apple MPS**: as of the PyTorch versions
this project targets, several MPS kernels do not have deterministic
implementations. Results on MPS should therefore be treated as
seed-controlled but not bitwise-reproducible across runs or devices.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility.

    Args:
        seed: Random seed to apply everywhere.

    Note:
        On CUDA, ``torch.use_deterministic_algorithms(True)`` is requested
        where available. On MPS, PyTorch does not currently guarantee
        deterministic kernels for all ops, so this function seeds the RNGs
        but does not claim perfect determinism on MPS.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not enable fully deterministic algorithms: %s", exc)

    if torch.backends.mps.is_available():
        logger.warning(
            "Running on Apple MPS: RNGs are seeded, but bitwise determinism "
            "is not guaranteed by PyTorch's current MPS backend."
        )

    logger.info("Global seed set to %d", seed)
