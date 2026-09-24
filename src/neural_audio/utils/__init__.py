"""Shared utilities: device selection, seeding, synthetic audio, logging."""

from neural_audio.utils.device import get_device
from neural_audio.utils.seed import seed_everything

__all__ = ["get_device", "seed_everything"]
