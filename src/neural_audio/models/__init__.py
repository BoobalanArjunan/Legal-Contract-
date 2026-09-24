"""Compact CNN encoder/decoder models for Mel-spectrogram autoencoding.

These are preliminary, non-novel building blocks for Phase 1 of the
project (see README.md "Current Limitations"). They are not claimed to be
a novel architecture.
"""

from neural_audio.models.encoder import ConvEncoder
from neural_audio.models.decoder import ConvDecoder
from neural_audio.models.autoencoder import ConvAutoencoder

__all__ = ["ConvEncoder", "ConvDecoder", "ConvAutoencoder"]
