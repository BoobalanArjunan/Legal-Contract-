"""Encoder + decoder wrapper for end-to-end Mel-spectrogram autoencoding."""

from __future__ import annotations

import torch
import torch.nn as nn

from neural_audio.models.decoder import ConvDecoder
from neural_audio.models.encoder import ConvEncoder, SUPPORTED_LATENT_DIMS

__all__ = ["ConvAutoencoder", "SUPPORTED_LATENT_DIMS"]


class ConvAutoencoder(nn.Module):
    """Combines :class:`ConvEncoder` and :class:`ConvDecoder`.

    Args:
        in_channels: Input/output channel count (1 for mono Mel spectrograms).
        base_channels: Base channel width shared by encoder and decoder.
        latent_dim: Latent dimensionality (one of 64, 128, 256, 512).
        num_residual_blocks: Residual blocks in the encoder.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        latent_dim: int = 256,
        num_residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = ConvEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_dim=latent_dim,
            num_residual_blocks=num_residual_blocks,
        )
        self.decoder = ConvDecoder(
            out_channels=in_channels,
            base_channels=base_channels,
            latent_dim=latent_dim,
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode then decode a batch of Mel spectrograms.

        Args:
            x: Tensor of shape ``(batch, in_channels, n_mels, frames)``.

        Returns:
            Tuple ``(reconstruction, latent)`` where ``reconstruction`` has
            the same shape as ``x`` and ``latent`` has shape
            ``(batch, latent_dim)``.
        """
        target_shape = (x.shape[-2], x.shape[-1])
        latent = self.encoder(x)
        reconstruction = self.decoder(latent, target_shape=target_shape)
        return reconstruction, latent

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the latent embedding for a batch of inputs."""
        return self.encoder(x)
