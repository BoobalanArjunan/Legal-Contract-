"""Device selection utility.

Automatically selects the best available compute device using the priority:

    MPS (Apple Silicon) -> CUDA -> CPU

The device is never hard-coded elsewhere in the codebase; callers should
obtain it via :func:`get_device`.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def get_device(verbose: bool = True) -> torch.device:
    """Select the best available torch device.

    Priority order: Apple MPS -> CUDA -> CPU.

    Args:
        verbose: If True, print/log a human-readable line identifying the
            selected device (e.g. "Device: Apple MPS").

    Returns:
        A ``torch.device`` instance.
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        label = "Device: Apple MPS"
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        label = "Device: CUDA"
    else:
        device = torch.device("cpu")
        label = "Device: CPU"

    if verbose:
        print(label)
        logger.info(label)

    return device
