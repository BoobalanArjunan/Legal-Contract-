"""Compact CNN encoder for Mel-spectrogram inputs.

Architecture (preliminary, not claimed to be novel):

    Mel spectrogram
    -> Conv2D -> BatchNorm -> ReLU
    -> Conv2D -> BatchNorm -> ReLU
    -> residual block(s)
    -> adaptive average pooling
    -> linear projection to latent vector

Supports latent dimensions of 64, 128, 256, or 512 without any
architectural rewrite — only the final linear projection's output size
changes.
"""

from __future__ import annotations

import torch
import torch.nn as nn

SUPPORTED_LATENT_DIMS = (64, 128, 256, 512)


class ResidualBlock2D(nn.Module):
    """A simple 2D convolutional residual block (same in/out channels)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ConvEncoder(nn.Module):
    """CNN encoder mapping a Mel spectrogram to a fixed-size latent vector.

    Args:
        in_channels: Number of input channels (1 for mono Mel spectrograms).
        base_channels: Number of channels after the first conv layer.
        latent_dim: Output latent dimensionality. Must be one of
            :data:`SUPPORTED_LATENT_DIMS`.
        num_residual_blocks: Number of residual blocks applied after the
            initial conv stack.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        latent_dim: int = 256,
        num_residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        if latent_dim not in SUPPORTED_LATENT_DIMS:
            raise ValueError(
                f"latent_dim must be one of {SUPPORTED_LATENT_DIMS}, got {latent_dim}"
            )
        if num_residual_blocks < 0:
            raise ValueError("num_residual_blocks must be >= 0")

        self.latent_dim = latent_dim
        hidden_channels = base_channels * 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock2D(hidden_channels) for _ in range(num_residual_blocks)]
        )

        self.pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.project = nn.Linear(hidden_channels, latent_dim)

        self._hidden_channels = hidden_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of Mel spectrograms.

        Args:
            x: Tensor of shape ``(batch, in_channels, n_mels, frames)``.

        Returns:
            Latent tensor of shape ``(batch, latent_dim)``.
        """
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (batch, channels, n_mels, frames), got {tuple(x.shape)}"
            )
        h = self.stem(x)
        h = self.residual_blocks(h)
        h = self.pool(h).flatten(1)  # (batch, hidden_channels)
        return self.project(h)
