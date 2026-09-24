"""Loss functions for representation learning."""

from __future__ import annotations

import torch.nn as nn

_LOSS_REGISTRY = {
    "mse": nn.MSELoss,
    "l1": nn.L1Loss,
}


def get_reconstruction_loss(name: str = "mse") -> nn.Module:
    """Return a reconstruction loss module by name.

    Args:
        name: One of "mse" or "l1".

    Returns:
        An instantiated loss module.

    Raises:
        ValueError: If ``name`` is not a recognized loss.
    """
    key = name.lower()
    if key not in _LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(_LOSS_REGISTRY)}")
    return _LOSS_REGISTRY[key]()
