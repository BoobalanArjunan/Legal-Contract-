"""Embedding extraction from a trained encoder.

Foundational utility (Phase 1): runs a DataLoader through a
:class:`~neural_audio.models.encoder.ConvEncoder` (or the encoder half of a
:class:`~neural_audio.models.autoencoder.ConvAutoencoder`) and collects the
resulting latent vectors and their labels. Downstream classifier training
and full representation-quality experiments are out of scope for Phase 1.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_embeddings(
    encoder: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, torch.Tensor | list[str]]:
    """Run a DataLoader through an encoder and collect latent embeddings.

    Args:
        encoder: A module mapping ``(batch, channels, n_mels, frames)`` to
            ``(batch, latent_dim)``, e.g. :class:`ConvEncoder`.
        loader: DataLoader yielding dicts with a ``"mel"`` tensor and a
            ``"label"`` field (as produced by ``AudioSegmentDataset``).
        device: Device to run inference on.

    Returns:
        Dict with:
            - ``"embeddings"``: tensor of shape ``(N, latent_dim)``.
            - ``"labels"``: list of length ``N`` with the corresponding labels.
    """
    encoder.eval()
    all_embeddings = []
    all_labels: list[str] = []

    for batch in loader:
        mel = batch["mel"].to(device)
        z = encoder(mel)
        all_embeddings.append(z.cpu())
        all_labels.extend(batch["label"])

    embeddings = (
        torch.cat(all_embeddings, dim=0) if all_embeddings else torch.empty(0)
    )
    return {"embeddings": embeddings, "labels": all_labels}
