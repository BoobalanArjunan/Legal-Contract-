"""Reconstruction-quality evaluation.

Foundational metrics only (Phase 1). No results are fabricated: these
functions compute metrics directly from model output on data supplied by
the caller.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def reconstruction_error(
    reconstruction: torch.Tensor, target: torch.Tensor, metric: str = "mse"
) -> float:
    """Compute a scalar reconstruction error between prediction and target.

    Args:
        reconstruction: Model output tensor.
        target: Ground-truth tensor, same shape as ``reconstruction``.
        metric: "mse" (mean squared error) or "mae" (mean absolute error).

    Returns:
        A single Python float.

    Raises:
        ValueError: If shapes mismatch or ``metric`` is unrecognized.
    """
    if reconstruction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: reconstruction {tuple(reconstruction.shape)} "
            f"vs target {tuple(target.shape)}"
        )
    if metric == "mse":
        return torch.mean((reconstruction - target) ** 2).item()
    if metric == "mae":
        return torch.mean((reconstruction - target).abs()).item()
    raise ValueError(f"Unknown metric '{metric}'. Use 'mse' or 'mae'.")
