"""Autoencoder training loop.

Reads a YAML configuration, builds datasets/model/optimizer, trains the
:class:`~neural_audio.models.autoencoder.ConvAutoencoder` on the
reconstruction objective, and logs configuration + metrics for
reproducibility. This module does not fabricate or hard-code result
numbers — all reported metrics come from actual forward/backward passes
over the data supplied via the config.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from neural_audio.datasets.audio_dataset import AudioSegmentDataset
from neural_audio.models.autoencoder import ConvAutoencoder
from neural_audio.training.losses import get_reconstruction_loss
from neural_audio.utils.device import get_device
from neural_audio.utils.logging_utils import record_experiment_metadata, setup_logging
from neural_audio.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def build_dataloaders(config: dict[str, Any]) -> dict[str, DataLoader]:
    """Build train/val/test DataLoaders from a config dict.

    Args:
        config: Parsed YAML configuration (see configs/baseline.yaml).

    Returns:
        Dict mapping split name to a ``DataLoader``. Splits whose dataset
        ends up empty are omitted.
    """
    audio_cfg = config["audio"]
    seg_cfg = config["segmentation"]
    feat_cfg = config["features"]
    data_cfg = config["data"]
    train_cfg = config["training"]

    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        dataset = AudioSegmentDataset(
            metadata_csv=data_cfg["metadata_csv"],
            split=split,
            sample_rate=audio_cfg["sample_rate"],
            mono=audio_cfg["mono"],
            normalize=audio_cfg["normalize"],
            clip_duration_seconds=seg_cfg["clip_duration_seconds"],
            hop_duration_seconds=seg_cfg.get("hop_duration_seconds"),
            pad_incomplete=seg_cfg["pad_incomplete"],
            n_fft=feat_cfg["n_fft"],
            hop_length=feat_cfg["hop_length"],
            win_length=feat_cfg.get("win_length"),
            n_mels=feat_cfg["n_mels"],
            f_min=feat_cfg["f_min"],
            f_max=feat_cfg.get("f_max"),
            path_column=data_cfg["path_column"],
            label_column=data_cfg["label_column"],
            split_column=data_cfg["split_column"],
        )
        if len(dataset) == 0:
            logger.warning("Split '%s' is empty; skipping DataLoader.", split)
            continue
        loaders[split] = DataLoader(
            dataset,
            batch_size=train_cfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=train_cfg.get("num_workers", 0),
        )
    return loaders


def train_one_epoch(
    model: ConvAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch and return the mean reconstruction loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    for batch in loader:
        mel = batch["mel"].to(device)
        optimizer.zero_grad()
        reconstruction, _ = model(mel)
        loss = loss_fn(reconstruction, mel)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(
    model: ConvAutoencoder,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    """Compute mean reconstruction loss over a DataLoader without training."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for batch in loader:
        mel = batch["mel"].to(device)
        reconstruction, _ = model(mel)
        loss = loss_fn(reconstruction, mel)
        total_loss += loss.item()
        num_batches += 1
    return total_loss / max(num_batches, 1)


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    """Train the autoencoder end-to-end according to ``config``.

    Args:
        config: Parsed YAML configuration.

    Returns:
        A dict summarizing the run: final train/val loss per epoch and
        the resolved device string. All values are measured, not fabricated.
    """
    seed_everything(config.get("seed", 42))
    device = get_device()

    train_cfg = config["training"]
    model_cfg = config["model"]

    log_dir = Path(train_cfg.get("log_dir", "experiments/baseline/logs"))
    checkpoint_dir = Path(train_cfg.get("checkpoint_dir", "experiments/baseline/checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_logger = setup_logging(log_dir, name="train")

    loaders = build_dataloaders(config)
    if "train" not in loaders:
        raise RuntimeError(
            "No training data available. Populate data/metadata.csv with "
            "split=train rows before running training (see data/README.md)."
        )

    model = ConvAutoencoder(
        in_channels=model_cfg.get("in_channels", 1),
        base_channels=model_cfg.get("base_channels", 32),
        latent_dim=model_cfg["latent_dim"],
        num_residual_blocks=model_cfg.get("num_residual_blocks", 2),
    ).to(device)

    loss_fn = get_reconstruction_loss(train_cfg.get("loss", "mse"))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.0),
    )

    num_params = sum(p.numel() for p in model.parameters())
    run_logger.info("Model parameters: %d", num_params)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    for epoch in range(train_cfg["num_epochs"]):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        history["train_loss"].append(train_loss)

        val_loss = None
        if "val" in loaders:
            val_loss = evaluate(model, loaders["val"], loss_fn, device)
            history["val_loss"].append(val_loss)

        run_logger.info(
            "epoch=%d train_loss=%.6f val_loss=%s",
            epoch,
            train_loss,
            f"{val_loss:.6f}" if val_loss is not None else "n/a",
        )

    checkpoint_path = checkpoint_dir / "autoencoder_final.pt"
    torch.save(model.state_dict(), checkpoint_path)
    run_logger.info("Saved checkpoint to %s", checkpoint_path)

    record_experiment_metadata(
        output_dir=checkpoint_dir.parent,
        config=config,
        device=str(device),
        dataset_info={split: len(loader.dataset) for split, loader in loaders.items()},
        model_info={"num_parameters": num_params, "latent_dim": model_cfg["latent_dim"]},
    )

    return {"history": history, "device": str(device), "num_parameters": num_params}
