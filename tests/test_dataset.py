"""Tests for AudioSegmentDataset, built entirely on synthetic audio."""

from __future__ import annotations

import csv

import pytest

from neural_audio.datasets.audio_dataset import AudioSegmentDataset
from neural_audio.utils.synthetic_audio import write_sine_wave_file


def _build_synthetic_dataset_csv(tmp_path):
    audio_dir = tmp_path / "raw"
    rows = []
    for i, (split, dur) in enumerate(
        [("train", 6.0), ("train", 4.0), ("val", 5.0), ("test", 5.0)]
    ):
        path = write_sine_wave_file(
            audio_dir / f"tone_{i}.wav", duration_seconds=dur, sample_rate=44100,
            frequency_hz=220.0 * (i + 1),
        )
        rows.append({"audio_path": str(path), "label": f"class_{i % 2}", "split": split})

    csv_path = tmp_path / "metadata.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def test_dataset_loads_correct_split(tmp_path):
    csv_path = _build_synthetic_dataset_csv(tmp_path)
    train_ds = AudioSegmentDataset(
        metadata_csv=csv_path, split="train", clip_duration_seconds=5.0, n_mels=32
    )
    val_ds = AudioSegmentDataset(
        metadata_csv=csv_path, split="val", clip_duration_seconds=5.0, n_mels=32
    )

    assert len(train_ds) > 0
    assert len(val_ds) > 0


def test_dataset_item_has_expected_keys(tmp_path):
    csv_path = _build_synthetic_dataset_csv(tmp_path)
    dataset = AudioSegmentDataset(
        metadata_csv=csv_path, split="train", clip_duration_seconds=5.0, n_mels=32
    )
    item = dataset[0]
    assert set(item.keys()) == {"mel", "label", "audio_path", "segment_index"}
    assert item["mel"].shape[0] == 1
    assert item["mel"].shape[1] == 32


def test_dataset_invalid_split_raises(tmp_path):
    csv_path = _build_synthetic_dataset_csv(tmp_path)
    with pytest.raises(ValueError):
        AudioSegmentDataset(metadata_csv=csv_path, split="bogus")


def test_dataset_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        AudioSegmentDataset(metadata_csv=tmp_path / "nope.csv", split="train")
