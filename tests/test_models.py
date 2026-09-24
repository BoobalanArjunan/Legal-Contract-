"""Tests for encoder/decoder/autoencoder shapes and device selection."""

from __future__ import annotations

import pytest
import torch

from neural_audio.models.autoencoder import ConvAutoencoder
from neural_audio.models.decoder import ConvDecoder
from neural_audio.models.encoder import SUPPORTED_LATENT_DIMS, ConvEncoder
from neural_audio.utils.device import get_device


@pytest.mark.parametrize("latent_dim", SUPPORTED_LATENT_DIMS)
def test_encoder_output_shape_for_all_supported_latent_dims(latent_dim):
    encoder = ConvEncoder(in_channels=1, base_channels=16, latent_dim=latent_dim)
    x = torch.randn(4, 1, 128, 87)  # batch, channels, n_mels, frames
    z = encoder(x)
    assert z.shape == (4, latent_dim)


def test_encoder_rejects_unsupported_latent_dim():
    with pytest.raises(ValueError):
        ConvEncoder(latent_dim=100)


def test_encoder_rejects_wrong_input_rank():
    encoder = ConvEncoder(latent_dim=64)
    with pytest.raises(ValueError):
        encoder(torch.randn(4, 128, 87))  # missing channel dim


def test_decoder_output_matches_target_shape():
    decoder = ConvDecoder(out_channels=1, base_channels=16, latent_dim=256)
    z = torch.randn(4, 256)
    out = decoder(z, target_shape=(128, 87))
    assert out.shape == (4, 1, 128, 87)


@pytest.mark.parametrize("target_shape", [(128, 44), (128, 87), (64, 200)])
def test_decoder_handles_varying_target_shapes(target_shape):
    decoder = ConvDecoder(out_channels=1, base_channels=16, latent_dim=128)
    z = torch.randn(2, 128)
    out = decoder(z, target_shape=target_shape)
    assert out.shape == (2, 1, *target_shape)


@pytest.mark.parametrize("latent_dim", SUPPORTED_LATENT_DIMS)
def test_autoencoder_roundtrip_shape(latent_dim):
    model = ConvAutoencoder(in_channels=1, base_channels=16, latent_dim=latent_dim)
    x = torch.randn(2, 1, 128, 87)
    reconstruction, latent = model(x)
    assert reconstruction.shape == x.shape
    assert latent.shape == (2, latent_dim)


def test_get_device_returns_valid_torch_device():
    device = get_device(verbose=False)
    assert device.type in {"mps", "cuda", "cpu"}
