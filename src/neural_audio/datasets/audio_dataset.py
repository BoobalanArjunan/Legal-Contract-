"""Metadata-CSV-driven audio dataset.

Reads a CSV with (at minimum) ``audio_path``, ``label``, and ``split``
columns and exposes fixed-length Mel-spectrogram segments as PyTorch
Dataset items. No audio files are bundled with this repository — the CSV
and referenced files must be supplied by the user (see data/README.md).

Train/test leakage guard: this dataset filters strictly by the requested
``split`` value from the CSV and never mixes rows across splits within a
single dataset instance. It also warns (rather than silently proceeding)
if the same ``audio_path`` appears under more than one split, since that
is a common source of leakage.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from neural_audio.preprocessing.audio_loader import load_audio
from neural_audio.preprocessing.features import compute_mel_spectrogram
from neural_audio.preprocessing.segmentation import segment_waveform

logger = logging.getLogger(__name__)

VALID_SPLITS = {"train", "val", "test"}


class AudioSegmentDataset(Dataset):
    """PyTorch Dataset yielding Mel-spectrogram segments for one split.

    Each item is a dict with keys:
        - ``"mel"``: tensor of shape ``(1, n_mels, frames)`` for the segment.
        - ``"label"``: the row's label string, or ``""`` if absent/unlabeled.
        - ``"audio_path"``: source file path (str), for traceability.
        - ``"segment_index"``: index of this segment within its source file.
    """

    def __init__(
        self,
        metadata_csv: str | Path,
        split: str,
        sample_rate: int = 44100,
        mono: bool = True,
        normalize: bool = True,
        clip_duration_seconds: float = 5.0,
        hop_duration_seconds: float | None = None,
        pad_incomplete: bool = True,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int | None = None,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float | None = None,
        path_column: str = "audio_path",
        label_column: str = "label",
        split_column: str = "split",
        base_dir: str | Path | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

        self.metadata_csv = Path(metadata_csv)
        self.split = split
        self.sample_rate = sample_rate
        self.mono = mono
        self.normalize = normalize
        self.clip_duration_seconds = clip_duration_seconds
        self.hop_duration_seconds = hop_duration_seconds
        self.pad_incomplete = pad_incomplete
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max
        self.base_dir = Path(base_dir) if base_dir else self.metadata_csv.parent

        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {self.metadata_csv}")

        rows = self._read_metadata(path_column, label_column, split_column)
        self._check_leakage(rows, path_column, split_column)

        self.rows = [r for r in rows if r[split_column] == split]
        if not self.rows:
            logger.warning(
                "No rows found for split=%r in %s", split, self.metadata_csv
            )

        # Index: (row_index, segment_index) built lazily via segment counts.
        self._path_column = path_column
        self._label_column = label_column

        self._segment_cache: dict[int, torch.Tensor] = {}
        self._index: list[tuple[int, int]] = self._build_index()

    def _read_metadata(
        self, path_column: str, label_column: str, split_column: str
    ) -> list[dict[str, Any]]:
        with open(self.metadata_csv, newline="") as f:
            reader = csv.DictReader(f)
            required = {path_column, split_column}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"metadata CSV must contain columns {required}, "
                    f"found {reader.fieldnames}"
                )
            rows = list(reader)

        for row in rows:
            if row.get(split_column) not in VALID_SPLITS:
                raise ValueError(
                    f"Invalid split value {row.get(split_column)!r} in "
                    f"{self.metadata_csv} (must be one of {VALID_SPLITS})"
                )
            row.setdefault(label_column, "")
        return rows

    @staticmethod
    def _check_leakage(
        rows: list[dict[str, Any]], path_column: str, split_column: str
    ) -> None:
        seen: dict[str, set[str]] = {}
        for row in rows:
            splits_for_path = seen.setdefault(row[path_column], set())
            splits_for_path.add(row[split_column])
        leaked = {p: s for p, s in seen.items() if len(s) > 1}
        if leaked:
            logger.warning(
                "Potential train/test leakage: %d audio path(s) appear in "
                "more than one split: %s",
                len(leaked),
                list(leaked.items())[:5],
            )

    def _resolve_path(self, audio_path: str) -> Path:
        p = Path(audio_path)
        if p.is_absolute():
            return p
        # Try relative to CSV location first, then repo cwd.
        candidate = self.base_dir / p
        return candidate if candidate.exists() else p

    def _build_index(self) -> list[tuple[int, int]]:
        index: list[tuple[int, int]] = []
        for row_idx, row in enumerate(self.rows):
            path = self._resolve_path(row[self._path_column])
            try:
                waveform, sr = load_audio(
                    path, sample_rate=self.sample_rate, mono=self.mono, normalize=self.normalize
                )
            except Exception as exc:
                logger.error("Skipping unreadable file %s: %s", path, exc)
                continue

            segments = segment_waveform(
                waveform,
                sample_rate=sr,
                clip_duration_seconds=self.clip_duration_seconds,
                hop_duration_seconds=self.hop_duration_seconds,
                pad_incomplete=self.pad_incomplete,
            )
            self._segment_cache[row_idx] = segments
            for seg_idx in range(segments.shape[0]):
                index.append((row_idx, seg_idx))
        return index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row_idx, seg_idx = self._index[idx]
        row = self.rows[row_idx]
        segment = self._segment_cache[row_idx][seg_idx]  # (channels, samples)

        mel = compute_mel_spectrogram(
            segment,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
        )

        return {
            "mel": mel,
            "label": row.get(self._label_column, ""),
            "audio_path": row[self._path_column],
            "segment_index": seg_idx,
        }
