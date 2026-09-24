"""Compact CNN decoder reconstructing a Mel spectrogram from a latent vector.

Phase 1 scope: the decoder reconstructs the Mel-spectrogram representation
(not raw waveform audio), mirroring the encoder's channel structure. Since
Mel spectrogram spatial size (n_mels x frames) can vary with input clip
length, the decoder's target shape is passed explicitly at forward time and
the decoder resizes its upsampled feature map to match exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvDecoder(nn.Module):
    """CNN decoder mapping a latent vector back to a Mel-spectrogram shape.

    Args:
        out_channels: Number of output channels (1 for mono Mel spectrograms).
        base_channels: Matches the encoder's ``base_channels``; the decoder
            mirrors the encoder's hidden channel width.
        latent_dim: Input latent dimensionality.
        init_size: Spatial size (height, width) of the feature map the
            latent vector is first projected into, before upsampling.
    """

    def __init__(
        self,
        out_channels: int = 1,
        base_channels: int = 32,
        latent_dim: int = 256,
        init_size: tuple[int, int] = (4, 4),
    ) -> None:
        super().__init__()
        hidden_channels = base_channels * 2
        self.hidden_channels = hidden_channels
        self.init_size = init_size

        self.project = nn.Linear(latent_dim, hidden_channels * init_size[0] * init_size[1])

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, target_shape: tuple[int, int]) -> torch.Tensor:
        """Decode a batch of latent vectors into Mel-spectrogram tensors.

        Args:
            z: Latent tensor of shape ``(batch, latent_dim)``.
            target_shape: Desired ``(n_mels, frames)`` of the output, e.g.
                matching the original encoder input.

        Returns:
            Reconstructed tensor of shape
            ``(batch, out_channels, n_mels, frames)``.
        """
        if z.dim() != 2:
            raise ValueError(f"Expected latent of shape (batch, latent_dim), got {tuple(z.shape)}")

        batch = z.shape[0]
        h = self.project(z)
        h = h.view(batch, self.hidden_channels, self.init_size[0], self.init_size[1])
        h = self.upsample(h)
        h = F.interpolate(h, size=target_shape, mode="bilinear", align_corners=False)
        return self.output_conv(h)
